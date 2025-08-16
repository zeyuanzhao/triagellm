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

PROMPT_TEMPLATES = {
    "general": """History of present illness: 
{hpi}
====
Personal information: 
{patient_info}""",
    "clinical": """History of present illness: 
{hpi}
====
Personal information: 
{patient_info}
====
Initial vitals:
{initial_vitals}.""",
    "context_general": """History of present illness: 
{hpi}
====
Personal information: 
{patient_info}
====
RAG context:
{context}""",
    "context_clinical": """History of present illness: 
{hpi}
====
Personal information: 
{patient_info}
====
Initial vitals:
{initial_vitals}.
====
RAG context:
{context}""",
}

TASK_TEMPLATES = {
    "diagnosis": """You are an experienced healthcare professional with expertise in determining the most appropriate diagnoses based on a patient's information.
Task: Determine the 3 most appropriate diagnoses.
Instructions:
- Analyze the patient's history of present illness, personal information, and initial vitals carefully.
- If RAG context (ranked roughly by relevance) is provided, use it only as a supplement. Do not rely on it exclusively or treat it as the primary source of information.
- Use each RAG document's associated query to understand its purpose and judge its relevance. Ignore all irrelevant information.
- Identify the top 3 most probable/relevant diagnoses based on the provided information, ordered by their likelihood of being correct.
- Respond with each diagnosis in a <diagnosis> tag. Separate by one newline.
Example response:
<diagnosis>Diagnosis 1</diagnosis>
<diagnosis>Diagnosis 2</diagnosis>
<diagnosis>Diagnosis 3</diagnosis>""",
    "specialty": """You are an experienced healthcare professional with expertise in determining the most appropriate medical specialty based on a patient's information.
Task: Determine the 3 most appropriate medical specialties.
Instructions:
- Analyze the patient's history of present illness, personal information, and initial vitals carefully.
- If RAG context (ranked roughly by relevance) is provided, use it only as a supplement. Do not rely on it exclusively or treat it as the primary source of information.
- Use each RAG document's associated query to understand its purpose and judge its relevance. Ignore all irrelevant information.
- Identify the top 3 most probable/relevant specialties based on the provided information, ordered by their likelihood of being correct.
- Respond with each specialty in a <specialty> tag. Separate by one newline.
Example response:
<specialty>Specialty 1</specialty>
<specialty>Specialty 2</specialty>
<specialty>Specialty 3</specialty>""",
    "triage": """You are a nurse with emergency and triage experience. You have expertise in determining the most appropriate triage level using the patient's information.
Task: Assign a triage level using the Emergency Severity Index (ESI), which ranges from ESI level 1 (highest acuity) to ESI level 5 (lowest acuity):
1: Assign if the patient requires immediate lifesaving intervention.
2: Assign if the patient is in a high-risk situation (e.g., confused, lethargic, disoriented, or experiencing severe pain/distress).
3: Assign if the patient requires two or more diagnostic or therapeutic interventions and their vital signs are within acceptable limits for non-urgent care.
4: Assign if the patient requires one diagnostic or therapeutic intervention (e.g., lab test, imaging, or EKG).
5: Assign if the patient does not require any diagnostic or therapeutic interventions beyond a physical exam (e.g., no labs, imaging, or wound care).
Instructions:
- Analyze the patient's history of present illness, personal information, and initial vitals carefully.
- If RAG context (ranked roughly by relevance) is provided, use it only as a supplement. Do not rely on it exclusively or treat it as the primary source of information.
- Use each RAG document's associated query to understand its purpose and judge its relevance. Ignore all irrelevant information.
- Identify the most appropriate triage level based on the provided information.
- Respond only with one <acuity> tag with an ESI level ranging from 1 to 5.
Example response:
<acuity>[integer 1-5]</acuity>""",
    "augment_rag_query": """You are a clinical decision support assistant with expertise in generating structured summaries and vector database queries based on patient information.
Task 1: Generate a structured summary of the patient's information
Instructions:
- Generate a structured summary that captures the key aspects of the patient's case.
- Must use the following headers exactly (including asterisks).
- If no information is available for a header, write "None mentioned."
- Do not guess values not mentioned. You may infer commonly implied negatives or risk factors (e.g., "No smoking history" if suggestive).
- The content should be comprehensive yet succinct. Do not fix the length; capture all medically relevant details.
- Use full medical terminology; expand any ambiguous acronyms.
- For all numerical values, briefly interpret their clinical meaning by adding a short qualifier phrase. (e.g., "Normal blood pressure", "Elderly", "High fever")
- After each header, insert a single newline. Between sections, insert two newlines.
- List content as bullet points using "- " at the start of each line.
- Wrap the entire summary in a <summary> tag.
Headers:
**Demographics:**
**Chief Complaint**
**HPI Summary:**
**Key Symptoms:**
**Relevant Past Medical & Social History:**
**Relevant Medications & Allergies:**
**Key Vitals & Labs:**
**Imaging & Studies:**

Task 2: Generate 5 clinically relevant questions to retrieve relevant medical literature from a vector database.
Instructions:
- Generate 5 questions to retrieve documents that would help with clinical decision-making.
- Must be descriptive, yet concise as the database will only see the individual questions without context.
- Wrap each question in a <query> tag and separate by one newline.
""",
}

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
                            f"\nCUDA memory error. Reducing batch size to {current_batch_size} and retrying..."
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

    def _build_prompt(
        self, sample, system_prompt, user_prompt, context=None
    ) -> list[dict]:
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt.format(
                    hpi=sample.get("HPI", sample.get("hpi", "")),
                    patient_info=sample.get("patient_info", ""),
                    initial_vitals=sample.get("initial_vitals", ""),
                    context=context if context else "",
                ),
            },
        ]

    def _separate_thinking(self, response) -> tuple[str | None, str | None]:
        if not self.thinking:
            return response, None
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

    def _predict_task(
        self, patient_info, task: str, scenario: str = "clinical"
    ) -> list[tuple[str | None, str | None]]:
        assert task in TASK_TEMPLATES, f"Task '{task}' does not exist."
        assert scenario in PROMPT_TEMPLATES, f"Scenario '{scenario}' does not exist."

        system_prompt = TASK_TEMPLATES[task]
        user_prompt_name = "context_" + scenario if self.rag else scenario
        user_prompt = PROMPT_TEMPLATES[user_prompt_name]

        inputs = []

        if isinstance(patient_info, pd.DataFrame):
            context = None
            if self.rag:
                rag_inputs = []
                for _, row in patient_info.iterrows():
                    rag_inputs.append(
                        self._build_prompt(
                            row, system_prompt, PROMPT_TEMPLATES[scenario]
                        )[1]["content"]
                    )
                context = self._medrag_retrieve(
                    rag_inputs,
                    k=8,
                    batch_size=128,
                    augment_system_prompt="augment_rag_query",
                )
                context = [self._format_medrag(documents) for documents in context]  # type: ignore
            for i, row in enumerate(patient_info.iterrows()):
                inputs.append(
                    self._build_prompt(
                        row[1],
                        system_prompt,
                        user_prompt,
                        context[i] if self.rag and context else None,
                    )
                )
        elif isinstance(patient_info, list):
            context = None
            if self.rag:
                rag_inputs = []
                for item in patient_info:
                    rag_inputs.append(
                        self._build_prompt(item, system_prompt, user_prompt)[1][
                            "content"
                        ]
                    )
                context = self._medrag_retrieve(
                    rag_inputs,
                    k=8,
                    batch_size=128,
                    augment_system_prompt="augment_rag_query",
                )
                context = [self._format_medrag(documents) for documents in context]  # type: ignore
            for i, item in enumerate(patient_info):
                if not isinstance(item, (dict, pd.Series)):
                    raise ValueError("List elements must be dict or Series")
                inputs.append(
                    self._build_prompt(
                        item,
                        system_prompt,
                        user_prompt,
                        context[i] if self.rag and context else None,
                    )
                )
        else:
            raise ValueError("patient_info must be a DataFrame or list of dict/Series")

        results = self._generate(inputs)
        results = [self._separate_thinking(res) for res in results]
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
        self, patient_info, scenario: str = "clinical"
    ) -> list[tuple[str | int, str | None]] | tuple[str | int, str | None]:
        single = False
        if not isinstance(patient_info, (list, pd.DataFrame)):
            patient_info = [patient_info]
            single = True

        results = self._predict_task(patient_info, "triage", scenario)

        triages, thinkings = zip(*results)
        triages = [self._parse_triage(triage) for triage in triages]
        results = list(zip(triages, thinkings))
        return results[0] if single else results

    def _parse_specialty(self, specialty: str | None) -> list[str]:
        if specialty is None:
            return ["NO OUTPUT"] * 3
        try:
            spec1 = specialty.split("<specialty>")[1].split("</specialty>")[0]
            spec2 = specialty.split("<specialty>")[2].split("</specialty>")[0]
            spec3 = specialty.split("<specialty>")[3].split("</specialty>")[0]
            return [spec1, spec2, spec3]
        except Exception as e:
            print(f"Error parsing specialty: {specialty}", f"{e}")
            return ["PARSING ERROR"] * 3

    def predict_specialty(
        self, patient_info, scenario: str = "clinical"
    ) -> list[tuple[list[str], str | None]] | tuple[list[str], str | None]:
        single = False
        if not isinstance(patient_info, (list, pd.DataFrame)):
            patient_info = [patient_info]
            single = True

        results = self._predict_task(patient_info, "specialty", scenario)

        specialties, thinkings = zip(*results)
        specialties = [self._parse_specialty(specialty) for specialty in specialties]
        results = list(zip(specialties, thinkings))
        return results[0] if single else results

    def _parse_diagnosis(self, diagnosis: str | None) -> list[str]:
        if diagnosis is None:
            return ["NO OUTPUT"] * 3
        try:
            diag1 = diagnosis.split("<diagnosis>")[1].split("</diagnosis>")[0]
            diag2 = diagnosis.split("<diagnosis>")[2].split("</diagnosis>")[0]
            diag3 = diagnosis.split("<diagnosis>")[3].split("</diagnosis>")[0]
            return [diag1, diag2, diag3]
        except Exception as e:
            print(f"Error parsing diagnosis: {diagnosis}", f"{e}")
            return ["PARSING ERROR"] * 3

    def predict_diagnosis(
        self, patient_info, scenario: str = "clinical"
    ) -> list[tuple[list[str], str | None]] | tuple[list[str], str | None]:
        single = False
        if not isinstance(patient_info, (list, pd.DataFrame)):
            patient_info = [patient_info]
            single = True

        results = self._predict_task(patient_info, "diagnosis", scenario)

        diagnoses, thinkings = zip(*results)
        diagnoses = [self._parse_diagnosis(diagnosis) for diagnosis in diagnoses]
        results = list(zip(diagnoses, thinkings))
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
                        "content": TASK_TEMPLATES[augment_system_prompt],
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
    results = medllm.predict_diagnosis(df, scenario="clinical")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MedLLM")
    parser.add_argument("task", type=str, choices=["triage", "specialty", "diagnosis"])
    parser.add_argument(
        "--clinical",
        action="store_true",
        help="Use clinical scenario (default)",
    )
    parser.add_argument(
        "--general",
        action="store_true",
        help="Use general scenario",
    )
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

    args = parser.parse_args()

    if args.clinical and args.general:
        parser.error("Cannot use both clinical and general scenarios.")
    scenario = (
        "clinical" if args.clinical else ("general" if args.general else "clinical")
    )

    task = args.task
    num_samples = args.num_samples
    kwargs = {}
    for key, value in vars(args).items():
        if value is not None and key not in [
            "task",
            "clinical",
            "general",
            "num_samples",
        ]:
            kwargs[key.replace("-", "_")] = value
    medllm = MedLLM(**kwargs)

    col_base = (
        ("medrag_" if medllm.rag else "")
        + medllm.model_name.replace("-", "_").split("/")[-1].strip()
        + f"_{task}_"
        + scenario
    )
    data_filename = f"MIMIC-IV-Ext-{task.capitalize()}.csv"
    thinking_filename = f"df_{task}_{scenario}.csv"
    input_df = pd.read_csv(data_filename)
    input_df = input_df.head(num_samples) if num_samples else input_df

    if task == "triage":
        run_outputs = medllm.predict_triage(input_df, scenario=scenario)
    elif task == "specialty":
        run_outputs = medllm.predict_specialty(input_df, scenario=scenario)
    elif task == "diagnosis":
        run_outputs = medllm.predict_diagnosis(input_df, scenario=scenario)
    else:
        raise ValueError(f"Unknown task: {task}")
    if not isinstance(run_outputs, list):
        run_outputs = [run_outputs]
    preds = [res[0] for res in run_outputs]
    run_thinkings = [res[1] for res in run_outputs]

    if "stay_id" not in input_df.columns:
        raise ValueError("Required column 'stay_id' not found in input DataFrame.")

    merged_df = pd.read_csv(data_filename)
    if "stay_id" not in merged_df.columns:
        raise ValueError(f"Required column 'stay_id' not found in {data_filename}.")
    if os.path.exists(thinking_filename):
        _thinking_cols_df = pd.read_csv(thinking_filename)
    else:
        _thinking_cols_df = pd.DataFrame(columns=["stay_id"])
    suffix = 0
    col_name = col_base
    thinking_col = col_base + "_thinking"
    existing_cols = set(merged_df.columns).union(set(_thinking_cols_df.columns))
    while (col_name in existing_cols) or (thinking_col in existing_cols):
        suffix += 1
        col_name = f"{col_base}_{suffix}"
        thinking_col = f"{col_base}_{suffix}_thinking"
    pred_df = pd.DataFrame(
        {
            "stay_id": input_df["stay_id"].values,
            col_name: preds,
            thinking_col: run_thinkings,
        }
    )

    merged_df = merged_df.merge(
        pred_df[["stay_id", col_name]], on="stay_id", how="left"
    )

    if os.path.exists(thinking_filename):
        thinking_df = pd.read_csv(thinking_filename)
    else:
        thinking_df = merged_df[["stay_id"]].copy()
    if "stay_id" not in thinking_df.columns:
        raise ValueError(f"Required column 'stay_id' not found in {thinking_filename}.")
    thinking_df = thinking_df.merge(
        pred_df[["stay_id", col_name, thinking_col]],
        on="stay_id",
        how="left",
    )

    merged_df.to_csv(data_filename, index=False)
    thinking_df.to_csv(thinking_filename, index=False)

# diagnosis --clinical --rag --rag-remote --model-name Qwen/Qwen3-8B --device-map cuda:0 --corpus-name MedCorp -n 20 --thinking
