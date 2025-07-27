import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import time
import pandas as pd
import re
import ast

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


class MedLLM:
    def __init__(
        self,
        model_name="Qwen/Qwen3-4B",
        rag=False,
        device_map="auto",
        torch_dtype="auto",
        corpus_dir="./corpus",
        max_new_tokens=32768,
        thinking=True,
        batch_size=32,
    ):
        self.model_name = model_name
        self.rag = rag
        self.device_map = device_map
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
            for i in tqdm(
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

    def predict_specialty(self, patient_info, scenario: str = "clinical") -> list[tuple[list[str], str | None]] | tuple[list[str], str | None]:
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

    def predict_diagnosis(self, patient_info, scenario: str = "clinical") -> list[tuple[list[str], str | None]] | tuple[list[str], str | None]:
        single = False
        if not isinstance(patient_info, (list, pd.DataFrame)):
            patient_info = [patient_info]
            single = True

        results = self._predict_task(patient_info, "diagnosis", scenario)

        diagnoses, thinkings = zip(*results)
        diagnoses = [self._parse_diagnosis(diagnosis) for diagnosis in diagnoses]
        results = list(zip(diagnoses, thinkings))
        return results[0] if single else results


if __name__ == "__main__":
    medllm = MedLLM(batch_size=128, device_map="cuda:2")
    # prompts = [[{"role": "user", "content": "What are the symptoms of diabetes?"}]]
    # response = medllm._generate(prompts)

    print(
        medllm.predict_diagnosis(
            {
                "HPI": "Patient presents with chest pain and shortness of breath.",
                "patient_info": "45-year-old male with a history of hypertension.",
                "initial_vitals": "BP 140/90, HR 80, RR 16",
            }
        )
    )
    print(
        medllm.predict_diagnosis(
            [
                {
                    "HPI": "Patient presents with chest pain and shortness of breath.",
                    "patient_info": "45-year-old male with a history of hypertension.",
                    "initial_vitals": "BP 140/90, HR 80, RR 16",
                }
            ]
            * 2
        )
    )
