import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import tqdm
import time
import pandas as pd
import re
import os
import json
import faiss
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Transformer, Pooling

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
- If RAG context is provided, use it to inform your decision. Use only relevant information.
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
- If RAG context is provided, use it to inform your decision. Use only relevant information.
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
- If RAG context is provided, use it to inform your decision. Use only relevant information.
- Identify the most appropriate triage level based on the provided information.
- Respond only with one <acuity> tag with an ESI level ranging from 1 to 5.
Example response:
<acuity>[integer 1-5]</acuity>""",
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
        corpus_dir="./corpus",
        max_new_tokens=32768,
        thinking=True,
        batch_size=32,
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
        with torch.inference_mode():
            for i in tqdm.tqdm(
                range(0, len(prompts), self.batch_size), desc="Generating", unit="batch"
            ):
                batch = prompts[i : i + self.batch_size]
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
        end_time = time.time()
        elapsed = end_time - start_time
        print(f"Total time: {elapsed:.2f} seconds")
        print(f"Total tokens generated: {total_tokens}")
        print(f"Throughput: {total_tokens / elapsed:.2f} tokens/sec")
        print(f"Samples/sec: {len(prompts) / elapsed:.2f}")
        return results[0] if single else results

    def _build_prompt(self, sample, system_prompt, user_prompt, rag) -> list[dict]:
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt.format(
                    hpi=sample.get("HPI", sample.get("hpi", "")),
                    patient_info=sample.get("patient_info", ""),
                    initial_vitals=sample.get("initial_vitals", ""),
                    context=sample.get("context", "") if rag else "",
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
            for _, row in patient_info.iterrows():
                inputs.append(
                    self._build_prompt(row, system_prompt, user_prompt, self.rag)
                )
        elif isinstance(patient_info, list):
            for item in patient_info:
                if isinstance(item, (dict, pd.Series)):
                    inputs.append(
                        self._build_prompt(item, system_prompt, user_prompt, self.rag)
                    )
                else:
                    raise ValueError("List elements must be dict or Series")
        else:
            raise ValueError(
                "patient_info must be a DataFrame, Series, dict, or list of dict/Series"
            )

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


class CustomizeSentenceTransformer(
    SentenceTransformer
):  # Change the default pooling from "MEAN" to "CLS"

    def _load_auto_model(self, model_name_or_path, *args, **kwargs):
        """
        Creates a simple Transformer + CLS Pooling model and returns the modules
        """
        print(
            "No sentence-transformers model found with name {}. Creating a new one with CLS pooling.".format(
                model_name_or_path
            )
        )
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
        if ("cpu" not in self.device) and torch.cuda.is_available():
            device_ids = (
                index_gpus
                if index_gpus is not None
                else list(range(torch.cuda.device_count()))
            )
            print(f"Using GPUs {device_ids}")
            res = [faiss.StandardGpuResources() for _ in device_ids]
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            self.index = faiss.index_cpu_to_gpu_multiple_py(
                res, self.index, co=co, gpus=device_ids
            )
        self.embedding_model = CustomizeSentenceTransformer(
            self.embedding_model, device=self.device
        )
        self.embedding_model.eval()

    def retrieve(self, questions, k=32, batch_size=128, **kwargs):
        single = isinstance(questions, str)
        if single:
            questions = [questions]
        with torch.no_grad():
            query_embeds = self.embedding_model.encode(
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
        self.embedding_model = embedding_model
        self.corpus_name = corpus_name
        self.db_dir = db_dir
        self.device = (
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.index_gpus = (
            index_gpus
            if index_gpus is not None
            else list(range(torch.cuda.device_count()))
        )

        assert self.corpus_name in CORPUS_NAMES

        self.retrievers = []
        for corpus_name in CORPUS_NAMES[self.corpus_name]:
            self.retrievers.append(
                MedRAGRetriever(
                    embedding_model=self.embedding_model,
                    corpus_name=self.corpus_name,
                    db_dir=self.db_dir,
                    device=self.device,
                    index_gpus=self.index_gpus,
                )
            )

        self.docExt = MedRAGDocExtractor(
            db_dir=self.db_dir, corpus_name=self.corpus_name
        )

    def retrieve(
        self,
        questions,
        k=32,
        batch_size=128,
    ):
        single = isinstance(questions, str)
        if single:
            questions = [questions]

        all_texts = [[]] * len(questions)
        all_scores = [[]] * len(questions)

        for i in range(len(CORPUS_NAMES[self.corpus_name])):
            corpus_ids, corpus_scores = self.retrievers[i].retrieve(
                questions, k=k, batch_size=batch_size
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


if __name__ == "__main__":
    retriever = MedRAGRetrieverSystem(
        embedding_model="ncbi/MedCPT-Query-Encoder",
        corpus_name="MedCorp",
        db_dir="./corpus",
        device="cuda"
        index_gpus=None
    )
    questions = [
        "What is the treatment for hypertension?",
        "What are the symptoms of diabetes?",
    ]
    ids, scores = retriever.retrieve(questions, k=5)
    print("Retrieved IDs:", ids)
    print("Scores:", scores)
