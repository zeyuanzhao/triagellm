import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import tqdm
import time
import pandas as pd
import re
import os
import json
import faiss
import regex
from sentence_transformers import SentenceTransformer, CrossEncoder
from sentence_transformers.models import Transformer, Pooling
import requests
import argparse
from peft import PeftModel
from templates import SYSTEM_TEMPLATES
from filelock import Timeout, FileLock


CORPUS_NAMES = {
    "PubMed": ["pubmed"],
    "Textbooks": ["textbooks"],
    "StatPearls": ["statpearls"],
    "Wikipedia": ["wikipedia"],
    "MedText": ["textbooks", "statpearls"],
    "MedCorp": ["pubmed", "textbooks", "statpearls", "wikipedia"],
}


class MedLLM:
    def __init__(
        self,
        model_name="Qwen/Qwen3-4B",
        rag=False,
        device_map=None,
        torch_dtype="auto",
        corpus_dir="./MedRAG/corpus",
        max_new_tokens=32768,
        thinking=False,
        batch_size=32,
        corpus_name="MedCorp",
        index_gpus=None,
        rag_query_augmentation=True,
        rag_server_url: str | None = "http://127.0.0.1:8000",
        rag_remote: bool = False,
        reasoning_effort = "high",
        peft_model = None,
    ):
        self.model_name = model_name
        self.rag = rag
        self.device_map = (
            device_map
            if device_map is not None
            else ("auto" if torch.cuda.is_available() else "cpu")
        )
        self.corpus_dir = corpus_dir
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.batch_size = batch_size
        self.corpus_name = corpus_name
        self.index_gpus = index_gpus
        self.rag_query_augmentation = rag_query_augmentation
        self.rag_server_url = rag_server_url
        self.rag_remote = rag_remote
        self.reasoning_effort = reasoning_effort
        self.peft_model = peft_model

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            attn_implementation="flash_attention_2",
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=torch_dtype,
        )
        # self.model.generation_config.cache_implementation = "static"
        # self.model.forward = torch.compile(
        #     self.model.forward, mode="reduce-overhead", fullgraph=True
        # )
        
        if self.peft_model:
            print("Loading PEFT model:", self.peft_model)
            self.model = PeftModel.from_pretrained(self.model, self.peft_model)
            self.model = self.model.merge_and_unload()

        if self.rag:
            if self.rag_remote:
                self.retriever = RemoteMedRAGRetrieverSystem(
                    server_url=self.rag_server_url or "http://127.0.0.1:8000"
                )
            else:
                self.retriever = MedRAGRetrieverSystem(
                    embedding_model="ncbi/MedCPT-Query-Encoder",
                    corpus_name=self.corpus_name,
                    db_dir=self.corpus_dir,
                    index_gpus=self.index_gpus,
                )
            self.reranker = MedRAGReranker()

    def _generate(self, prompts: list | list[list]) -> list[str | None]:
        single = False
        if not (
            isinstance(prompts, list) and all(isinstance(x, list) for x in prompts)
        ):
            prompts = [prompts]
            single = True
        results = []
        total_tokens = 0
        start_time = time.time()
        current_batch_size = self.batch_size

        with torch.inference_mode():
            i = 0
            pbar = tqdm.tqdm(total=len(prompts), desc="Generating", unit="sample")

            while i < len(prompts):
                batch = prompts[i : i + current_batch_size]

                try:
                    inputs = self.tokenizer.apply_chat_template(
                        batch,
                        add_generation_prompt=True,
                        enable_thinking=self.thinking,
                        tokenize=False,
                        reasoning_effort=self.reasoning_effort
                    )
                    input_ids = self.tokenizer(
                        inputs,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                    ).to(self.model.device)
                    output_ids = self.model.generate(
                        **input_ids,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=True,
                        use_cache=True,
                    )
                    for out_ids, in_ids in zip(output_ids, input_ids["input_ids"]):
                        if "gpt-oss" in self.model_name:
                            output_text = self.tokenizer.decode(out_ids[in_ids.shape[-1] - 2 :])
                        else:
                            output_text = self.tokenizer.decode(
                                out_ids[len(in_ids) :], skip_special_tokens=True
                            )
                        results.append(output_text)
                        total_tokens += len(out_ids) - len(in_ids)

                    i += current_batch_size
                    pbar.update(len(batch))
                    current_batch_size = self.batch_size

                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                        torch.cuda.empty_cache()
                        current_batch_size = current_batch_size // 2
                        print(
                            f"CUDA memory error. Reducing batch size to {current_batch_size} and retrying..."
                        )

                        if current_batch_size == 0:
                            print("Cannot reduce batch size further. Aborting.")
                            raise e
                    else:
                        raise e
            pbar.close()

        end_time = time.time()
        elapsed = end_time - start_time
        print(f"Total time: {elapsed:.2f} seconds")
        print(f"Total tokens generated: {total_tokens}")
        print(f"Throughput: {total_tokens / elapsed:.2f} tokens/sec")
        print(f"Samples/sec: {len(prompts) / elapsed:.2f}")
        return results[0] if single else results

    def _build_user_prompt(self, fields: dict[str, str]) -> str:
        res = "\n\n".join(
            [f"==== {field} ====\n{value}" for field, value in fields.items()]
        )
        return res

    def _build_prompt(self, fields, system_template) -> list[dict]:
        user_prompt = self._build_user_prompt(fields)
        return [
            {"role": "system", "content": SYSTEM_TEMPLATES[system_template]},
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

    def _separate_thinking(self, response) -> tuple[str | None, str | None]:
        if "gpt-oss" in self.model_name:
            thinking_pattern = r"\<\|start\|\>assistant\<\|channel\|\>analysis\<\|message\|\>(.*?)\<\|end\|\>"
            thinking_match = re.search(thinking_pattern, response, flags=re.DOTALL)
            reasoning = None
            output = None
            if thinking_match:
                reasoning = thinking_match.group(0).strip()
            output_pattern = r"\<\|start\|\>assistant\<\|channel\|\>final\<\|message\|\>(.*?)\<\|return\|\>"
            output_match = re.search(output_pattern, response, flags=re.DOTALL)
            if output_match:
                output = output_match.group(0).strip()
            return output, reasoning
        else:
            thinking_pattern = r"<think>(.*?)</think>"
            thinking_match = re.search(thinking_pattern, response, flags=re.DOTALL)
            thinking_content = thinking_match.group(0).strip() if thinking_match else None
            if thinking_match:
                output_content = re.sub(
                    thinking_pattern, "", response, flags=re.DOTALL
                ).strip()
            elif not thinking_match and "<think>" in response:
                thinking_content = response.strip()
                output_content = None
            else:
                output_content = response.strip()
            return output_content, thinking_content

    def _format_medrag(self, documents: list[dict]) -> str:
        result = ""
        for i, document in enumerate(documents):
            result += f"Query: {document[2]}\n"
            result += f"Document {i}: {document[0]['title']}\n"
            result += f"Content: {document[0]['content']}\n\n"
        return result

    def _predict_task(self, patient_info, task: str) -> list[dict[str, str | None]]:
        assert task in SYSTEM_TEMPLATES, f"Task '{task}' does not exist."

        if isinstance(patient_info, pd.DataFrame):
            patient_info = [row for _, row in patient_info.iterrows()]
        elif not isinstance(patient_info, list):
            raise ValueError("patient_info must be a DataFrame or list of dict/Series")

        context = None
        all_fields = []
        for row in patient_info:
            if "triage" in task:
                fields = {
                    "Patient Info": row.get("patient_info", ""),
                    "Initial Vitals": row.get("initial_vitals", ""),
                    "Chief Complaint": row.get("chief_complaint", ""),
                    "Pain Level (0-10)": row.get("pain", ""),
                    "History of Present Illness": row.get("triage_hpi", ""),
                }
            elif "specialty" in task or "diagnosis" in task:
                fields = {
                    "Patient Info": row.get("patient_info", ""),
                    "Initial Vitals": row.get("initial_vitals", ""),
                    "Chief Complaint": row.get("chief_complaint", ""),
                    "Pain Level (0-10)": row.get("pain", ""),
                    "History of Present Illness": row.get("hpi", ""),
                    "Past Medical History": row.get("pmh", ""),
                    "Physical Exam": row.get("physical", ""),
                }
            else:
                raise ValueError(f"Unknown task: {task}")
            all_fields.append(fields)
        if self.rag:
            rag_inputs = []
            for fields in all_fields:
                rag_inputs.append(
                    self._build_prompt(
                        fields,
                        task,
                    )[
                        1
                    ]["content"]
                )
            context = self._medrag_retrieve(
                rag_inputs,
                k=8,
                batch_size=128,
                augment_system_prompt="augment_rag_query",
            )
            context = [self._format_medrag(documents) for documents in context]  # type: ignore
            for i, fields in enumerate(all_fields):
                fields["RAG Context"] = context[i]
        inputs = []
        for fields in all_fields:
            inputs.append(
                self._build_prompt(
                    fields,
                    task,
                )
            )

        results = self._generate(inputs)
        results = [
            {
                **(
                    (lambda x: {"content": x[0], "thinking": x[1]})(
                        self._separate_thinking(res)
                    )
                ),
                "input": inputs[i][1]["content"],
            }
            for i, res in enumerate(results)
        ]
        return results

    def _parse_triage(self, triage: str | None) -> str | int:
        if triage is None:
            return "NO OUTPUT"
        try:
            triage = triage.split("<acuity>")[-1].split("</acuity>")[0].strip()
            return int(triage)
        except Exception as e:
            print(f"Error parsing triage: {triage}", f"{e}")
            return "PARSING ERROR"

    def predict_triage(
        self, patient_info
    ) -> list[dict[str, str | int]] | dict[str, str | int]:
        single = False
        if not isinstance(patient_info, (list, pd.DataFrame)):
            patient_info = [patient_info]
            single = True

        results = self._predict_task(patient_info, "triage")

        results = [
            {**result, "content": self._parse_triage(result["content"])}
            for result in results
        ]
        return results[0] if single else results

    def _parse_specialty(self, specialty: str | None) -> list[str] | None:
        if specialty is None:
            return None
        try:
            return regex.findall(r"<specialty>(.*?)</specialty>", specialty, flags=regex.DOTALL)
        except Exception as e:
            print(f"Error parsing specialty: {specialty}", f"{e}")
            return None


    def predict_specialty(
        self, patient_info
    ) -> list[dict[str, list[str]]] | dict[str, list[str]]:
        single = False
        if not isinstance(patient_info, (list, pd.DataFrame)):
            patient_info = [patient_info]
            single = True

        results = self._predict_task(patient_info, "specialty_single") # TODO

        results = [
            {**result, "content": self._parse_specialty(result["content"])}
            for result in results
        ]

        return results[0] if single else results

    def _parse_diagnosis(self, diagnosis: str | None) -> list[str] | None:
        if diagnosis is None:
            return None
        try:
            return regex.findall(r"<diagnosis>(.*?)</diagnosis>", diagnosis, flags=regex.DOTALL)
        except Exception as e:
            print(f"Error parsing diagnosis: {diagnosis}", f"{e}")
            return None

    def predict_diagnosis(
        self, patient_info
    ) -> (
        list[dict[str, list[str]]] | dict[str, list[str]]
    ):
        single = False
        if not isinstance(patient_info, (list, pd.DataFrame)):
            patient_info = [patient_info]
            single = True

        results = self._predict_task(patient_info, "diagnosis")

        results = [
            {**result, "content": self._parse_diagnosis(result["content"])}
            for result in results
        ]
        
        return results[0] if single else results

    def _parse_augmented_rag_query(self, query: str) -> list[str]:
        queries = regex.findall(r"<query>(.*?)</query>", query, flags=regex.DOTALL)
        queries = [q.strip() for q in queries if q.strip()]
        if not queries:
            return []
        return queries

    def _parse_structured_summary(self, query: str) -> str | None:
        summary = regex.search(r"<summary>(.*?)</summary>", query, flags=regex.DOTALL)
        if summary:
            return summary.group(1).strip()
        return None

    def _augment_rag_query(
        self, questions: str | list[str], augment_system_prompt="augment_rag_query"
    ) -> (
        list[tuple[tuple[list[str], str | None], str | None]]
        | tuple[tuple[list[str], str | None], str | None]
    ):
        single = False
        if isinstance(questions, str):
            questions = [questions]
            single = True
        inputs = []
        for question in questions:
            inputs.append(
                [
                    {
                        "role": "system",
                        "content": SYSTEM_TEMPLATES[augment_system_prompt],
                    },
                    {"role": "user", "content": question},
                ]
            )
        results = self._generate(inputs)

        contents, thinkings = zip(*[self._separate_thinking(res) for res in results])
        augmented_queries = [self._parse_augmented_rag_query(q) for q in contents]
        structured_summaries = [self._parse_structured_summary(q) for q in contents]
        results = list(zip(zip(augmented_queries, structured_summaries), thinkings))
        return results[0] if single else results

    def _medrag_retrieve(
        self,
        queries: str | list[str],
        k: int = 32,
        batch_size: int = 128,
        augment_system_prompt="augment_rag_query",
        query_with_summary: bool = True,
        **kwargs,
    ) -> list[dict] | list[list[dict]]:
        assert self.retriever
        single = False
        if isinstance(queries, str):
            queries = [queries]
            single = True
        if self.rag_query_augmentation:
            results = self._augment_rag_query(
                queries, augment_system_prompt=augment_system_prompt
            )
            assert isinstance(results, list)
            queries_summaries, thinkings = zip(*results)
            thinkings = list(thinkings)
            all_augmented_queries, structured_summaries = zip(*queries_summaries)
            all_augmented_queries = list(all_augmented_queries)
            structured_summaries = list(structured_summaries)
            all_query_docs = [
                dict(
                    zip(
                        augmented_queries,
                        [
                            doc_score[0]
                            for doc_score in zip(
                                *(
                                    self.retriever.retrieve(
                                        augmented_queries,
                                        k=32,
                                        batch_size=batch_size,
                                        **kwargs,
                                    )
                                )
                            )
                        ],
                    )
                )
                for augmented_queries in all_augmented_queries
            ]
            all_scores_docs = []
            for query_docs, structured_summary in tqdm.tqdm(
                list(zip(all_query_docs, structured_summaries)),
                desc="Reranking",
                unit="patient",
            ):
                scores_docs = []
                for query in query_docs:
                    full_query = (
                        structured_summary + "\n" + query
                        if query_with_summary
                        else query
                    )
                    contents = [doc["content"] for doc in query_docs[query]]
                    scores_docs.extend(
                        list(
                            zip(
                                query_docs[query],
                                self.reranker.predict(
                                    [(full_query, content) for content in contents],
                                    batch_size=batch_size,
                                    **kwargs,
                                ),
                                [query] * len(query_docs[query]),
                            )
                        )
                    )
                scores_docs.sort(key=lambda x: x[1], reverse=True)
                seen = set()
                unique_docs = []
                for doc, score, query in scores_docs:
                    doc_id = (
                        doc["id"] if isinstance(doc, dict) and "id" in doc else str(doc)
                    )
                    if doc_id not in seen:
                        seen.add(doc_id)
                        unique_docs.append((doc, score, query))
                scores_docs = unique_docs
                all_scores_docs.append(scores_docs[0:k])
            return all_scores_docs[0] if single else all_scores_docs
        else:
            docs = self.retriever.retrieve(
                queries, k=k, batch_size=batch_size, **kwargs
            )[0]
            return docs[0] if single else docs


class CustomizeSentenceTransformer(
    SentenceTransformer
):  # Change the default pooling from "MEAN" to "CLS"
    def _load_auto_model(self, model_name_or_path, *args, **kwargs):
        """
        Creates a simple Transformer + CLS Pooling model and returns the modules
        """
        # print(
        #     "No sentence-transformers model found with name {}. Creating a new one with CLS pooling.".format(
        #         model_name_or_path
        #     )
        # )
        token = kwargs.get("token", None)
        cache_folder = kwargs.get("cache_folder", None)
        revision = kwargs.get("revision", None)
        trust_remote_code = kwargs.get("trust_remote_code", False)
        if (
            "token" in kwargs
            or "cache_folder" in kwargs
            or "revision" in kwargs
            or "trust_remote_code" in kwargs
        ):
            transformer_model = Transformer(
                model_name_or_path,
                cache_dir=cache_folder,
                model_args={
                    "token": token,
                    "trust_remote_code": trust_remote_code,
                    "revision": revision,
                },
                tokenizer_args={
                    "token": token,
                    "trust_remote_code": trust_remote_code,
                    "revision": revision,
                },
            )
        else:
            transformer_model = Transformer(model_name_or_path)
        pooling_model = Pooling(transformer_model.get_word_embedding_dimension(), "cls")
        return [transformer_model, pooling_model]


class MedRAGReranker:
    def __init__(self, encoder_model="ncbi/MedCPT-Cross-Encoder", device=None):
        self.encoder_model = encoder_model
        self.device = (
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.encoder = CrossEncoder(self.encoder_model, device=self.device)
        self.encoder.eval()

    def predict(self, pairs, batch_size=32, **kwargs):
        with torch.no_grad():
            ranks = self.encoder.predict(pairs, batch_size=batch_size, **kwargs)
        return ranks


class MedRAGRetriever:
    def __init__(
        self,
        embedding_model="ncbi/MedCPT-Query-Encoder",
        corpus_name="textbooks",
        db_dir="./corpus",
        device=None,
        index_gpus=None,
    ):
        self.embedding_model = embedding_model
        self.corpus_name = corpus_name
        self.db_dir = db_dir
        self.device = (
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.index_dir = os.path.join(
            self.db_dir,
            self.corpus_name,
            "index",
            self.embedding_model.replace("Query-Encoder", "Article-Encoder"),
        )
        self.index = faiss.read_index(os.path.join(self.index_dir, "faiss.index"))
        self.metadatas = [
            json.loads(line)
            for line in open(os.path.join(self.index_dir, "metadatas.jsonl"))
            .read()
            .strip()
            .split("\n")
        ]
        if index_gpus and torch.cuda.is_available():
            print(f"Using GPUs {index_gpus} for {self.corpus_name} corpus.")
            res = [faiss.StandardGpuResources() for _ in index_gpus]
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            self.index = faiss.index_cpu_to_gpu_multiple_py(
                res, self.index, co=co, gpus=index_gpus
            )
        else:
            print(f"Using CPU for {self.corpus_name} corpus.")
        self.embedder = CustomizeSentenceTransformer(
            self.embedding_model, device=self.device
        )
        self.embedder.eval()

    def retrieve(self, questions, k=32, batch_size=128, **kwargs):
        single = isinstance(questions, str)
        if single:
            questions = [questions]
        with torch.no_grad():
            query_embeds = self.embedder.encode(
                questions, batch_size=batch_size, **kwargs
            )
        result = self.index.search(query_embeds, k=k)
        batch_ids = [
            [
                "_".join(
                    [self.metadatas[id]["source"], str(self.metadatas[id]["index"])]
                )
                for id in ids
            ]
            for ids in result[1]
        ]
        batch_scores = result[0].tolist()
        if single:
            batch_ids = batch_ids[0]
            batch_scores = batch_scores[0]
        return batch_ids, batch_scores


class MedRAGRetrieverSystem:
    def __init__(
        self,
        embedding_model="ncbi/MedCPT-Query-Encoder",
        corpus_name="MedCorp",
        db_dir="./corpus",
        device=None,
        index_gpus=None,
    ):
        print("Initializing MedRAG Retriever System...")
        self.embedding_model = embedding_model
        self.corpus_name = corpus_name
        self.db_dir = db_dir
        self.device = (
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.index_gpus = index_gpus

        assert self.corpus_name in CORPUS_NAMES

        self.retrievers = []
        for retriever_corpus_name in CORPUS_NAMES[self.corpus_name]:
            self.retrievers.append(
                MedRAGRetriever(
                    embedding_model=self.embedding_model,
                    corpus_name=retriever_corpus_name,
                    db_dir=self.db_dir,
                    device=self.device,
                    index_gpus=self.index_gpus,
                )
            )

        self.docExt = MedRAGDocExtractor(
            db_dir=self.db_dir, corpus_name=self.corpus_name
        )
        print("Finished initializing MedRAG Retriever System")

    def retrieve(self, questions, k=32, batch_size=128, **kwargs):
        single = isinstance(questions, str)
        if single:
            questions = [questions]

        all_texts = [[]] * len(questions)
        all_scores = [[]] * len(questions)

        for i in range(len(CORPUS_NAMES[self.corpus_name])):
            corpus_ids, corpus_scores = self.retrievers[i].retrieve(
                questions, k=k, batch_size=batch_size, **kwargs
            )
            corpus_texts = [self.docExt.extract(ids) for ids in corpus_ids]
            all_texts = [
                result[0] + result[1] for result in zip(all_texts, corpus_texts)
            ]
            all_scores = [
                result[0] + result[1] for result in zip(all_scores, corpus_scores)
            ]

        if single:
            all_texts = all_texts[0]
            all_scores = all_scores[0]

        return all_texts, all_scores


class MedRAGDocExtractor:
    def __init__(self, db_dir="./corpus", corpus_name="MedCorp"):
        print("Initializing the document extractor...")

        self.db_dir = db_dir
        self.corpus_name = corpus_name

        assert corpus_name in CORPUS_NAMES

        id2text_path = os.path.join(
            self.db_dir, "_".join([self.corpus_name, "id2text.json"])
        )

        if os.path.exists(id2text_path):
            self.dict = json.load(open(id2text_path, encoding="utf-8"))
        else:
            self.dict = {}
            for corpus in CORPUS_NAMES[self.corpus_name]:
                for fname in tqdm.tqdm(
                    sorted(os.listdir(os.path.join(self.db_dir, corpus, "chunk")))
                ):
                    if (
                        open(
                            os.path.join(self.db_dir, corpus, "chunk", fname),
                            encoding="utf-8",
                        )
                        .read()
                        .strip()
                        == ""
                    ):
                        continue
                    for i, line in enumerate(
                        open(
                            os.path.join(self.db_dir, corpus, "chunk", fname),
                            encoding="utf-8",
                        )
                        .read()
                        .strip()
                        .split("\n")
                    ):
                        item = json.loads(line)
                        _ = item.pop("contents", None)
                        # assert item["id"] not in self.dict
                        self.dict[item["id"]] = item
            with open(
                os.path.join(self.db_dir, "_".join([self.corpus_name, "id2text.json"])),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(self.dict, f)
        print("Initialization finished!")

    def extract(self, ids):
        output = []
        for i in ids:
            item = self.dict[i] if type(i) == str else self.dict[i["id"]]
            output.append(item)
        return output


class RemoteMedRAGRetrieverSystem:
    def __init__(self, server_url: str = "http://127.0.0.1:8000"):
        self.server_url = server_url.rstrip("/")

    def retrieve(self, questions, k=32, batch_size=128, **kwargs):
        single = isinstance(questions, str)
        if single:
            questions = [questions]
        try:
            resp = requests.post(
                f"{self.server_url}/retrieve",
                json={"queries": questions, "k": k, "batch_size": batch_size},
                timeout=30000,
            )
            resp.raise_for_status()
            data = resp.json()
            texts = data["texts"]
            scores = data["scores"]
        except Exception as e:
            print(f"Remote RAG retrieval failed: {e}")
            texts = [[] for _ in questions]
            scores = [[] for _ in questions]
        if single:
            texts = texts[0]
            scores = scores[0]
        return texts, scores


def test():
    medllm = MedLLM(
        model_name="Qwen/Qwen3-8B",
        rag=True,
        device_map="cuda:0",
        corpus_dir="./MedRAG/corpus",
        batch_size=32,
        corpus_name="MedCorp",
        index_gpus=[1, 2, 3, 4],
        rag_query_augmentation=True,
        thinking=True,
        max_new_tokens=32768,
        rag_remote=True,
    )
    df = pd.read_csv("./MIMIC-IV-Ext-Diagnosis.csv")
    df = df[["HPI", "patient_info", "initial_vitals", "gt_diagnosis"]].dropna()
    df = df.head(10)
    results = medllm.predict_diagnosis(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MedLLM")
    parser.add_argument("task", type=str, choices=["triage", "specialty", "diagnosis"])
    parser.add_argument(
        "--rag",
        action="store_true",
        help="Use RAG retrieval",
    )
    parser.add_argument(
        "--rag-remote",
        action="store_true",
        help="Use remote RAG retrieval",
    )
    parser.add_argument(
        "--rag-server-url",
        type=str,
        help="URL of the RAG server",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        help="Model name",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        help="Device map",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size",
    )
    parser.add_argument(
        "--index-gpus",
        type=int,
        nargs="*",
        help="List of GPU indices to use for indexing",
    )
    parser.add_argument(
        "--corpus-dir",
        type=str,
        help="Directory containing the corpus",
    )
    parser.add_argument(
        "--corpus-name",
        type=str,
        choices=list(CORPUS_NAMES.keys()),
        help="Name of the corpus to use",
    )
    parser.add_argument(
        "-n",
        "--num-samples",
        type=int,
        default=None,
        help="Number of predictions",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable thinking",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["low", "medium", "high"],
        default="medium",
        help="Reasoning effort level",
    )
    parser.add_argument(
        "--peft-model",
        type=str,
        default=None,
        help="Path to the PEFT model",
    )
    parser.add_argument(
        "--col-suffix",
        type=str,
        default=None,
        help="Column suffix to use",
    )

    args = parser.parse_args()

    task = args.task
    num_samples = args.num_samples
    col_suffix = args.col_suffix
    kwargs = {}
    for key, value in vars(args).items():
        if value is not None and key not in [
            "task",
            "num_samples",
            "col_suffix",
        ]:
            kwargs[key.replace("-", "_")] = value


    data_filename = f"data/test_{task}.csv"
    input_df = pd.read_csv(data_filename)
    input_df = input_df.head(num_samples) if num_samples else input_df

    medllm = MedLLM(**kwargs)
    col_base = (
        ("medrag_" if medllm.rag else "")
        + medllm.model_name.replace("-", "_").split("/")[-1].strip()
        + ("_peft_" + medllm.peft_model.replace("-", "_").replace("/", "_").strip() if medllm.peft_model else "")
        + ("_" + col_suffix if col_suffix else "")
        + f"_{task}"
    )

    if task == "triage":
        run_outputs = medllm.predict_triage(input_df)
    elif task == "specialty":
        run_outputs = medllm.predict_specialty(input_df)
    elif task == "diagnosis":
        run_outputs = medllm.predict_diagnosis(input_df)
    else:
        raise ValueError(f"Unknown task: {task}")
    if not isinstance(run_outputs, list):
        run_outputs = [run_outputs]
    contents = [res["content"] for res in run_outputs]
    thinkings = [res["thinking"] for res in run_outputs]
    inputs = [res["input"] for res in run_outputs]

    if "stay_id" not in input_df.columns:
        raise ValueError("Required column 'stay_id' not found in input DataFrame.")

    merged_df = pd.read_csv(data_filename)
    if "stay_id" not in merged_df.columns:
        raise ValueError(f"Required column 'stay_id' not found in {data_filename}.")
    suffix = 0
    col_name = col_base
    thinkings_col = col_base + "_thinking"
    inputs_col = col_base + "_input"
    existing_cols = set(merged_df.columns)
    while (col_name in existing_cols) or (thinkings_col in existing_cols) or (inputs_col in existing_cols):
        suffix += 1
        col_name = f"{col_base}_{suffix}"
        thinkings_col = f"{col_base}_thinking_{suffix}"
        inputs_col = f"{col_base}_input_{suffix}"
    pred_df = pd.DataFrame(
        {
            "stay_id": input_df["stay_id"].values,
            col_name: contents,
            thinkings_col: thinkings,
            inputs_col: inputs,
        }
    )

    merged_df = merged_df.merge(
        pred_df, on="stay_id", how="left"
    )
    
    lock = FileLock(data_filename + ".lock", timeout=60)
    with lock:
        merged_df.to_csv(data_filename, index=False)

    print("Saved to: ", col_name)

# diagnosis --rag --rag-remote --model-name Qwen/Qwen3-8B --device-map cuda:0 --corpus-name MedCorp -n 20 --thinking
# CUDA_VISIBLE_DEVICES=1 nohup python src/med_llm.py triage --model-name openai/gpt-oss-20b --peft-model models/gpt_oss_20b_triage_full_2/checkpoint-417 --device-map cuda:0 --batch-size 64 -n 192 --thinking --reasoning-effort medium > logs/triage_oss_2_417.log 2>&1 &