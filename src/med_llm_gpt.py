from dotenv import load_dotenv

load_dotenv()

from filelock import FileLock
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import regex
import pandas as pd
from openai import OpenAI
from templates import SYSTEM_TEMPLATES
import tqdm


class MedLLM:
    def __init__(
        self,
        model_name="gpt-5",
        thinking=False,
        reasoning_effort="medium",
        parallelism=4,
    ):
        self.model_name = model_name
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.parallelism = parallelism
        self.client = OpenAI()

    def _request_openai(self, prompt: list):
        attempts = 3
        for attempt in range(attempts):
            try:
                response = self.client.responses.create(model=self.model_name, input=prompt, reasoning={"summary": "auto"})  # type: ignore
                return response
            except Exception as e:
                if attempt < attempts - 1:
                    print(f"Rate Limited: attempt {attempt+1} of {attempts}")
                    backoff = 60 * (attempt + 1)
                    time.sleep(backoff)
                    continue
                print("Rate Limited: max attempts reached")
                return None

    def _generate(self, prompts: list | list[list]) -> list[dict[str, str | None]]:
        parallelism = self.parallelism
        pointer = 0

        results = []
        with tqdm.tqdm(total=len(prompts)) as pbar:
            while pointer < len(prompts):
                batch = prompts[pointer : pointer + parallelism]
                with ThreadPoolExecutor(max_workers=len(batch)) as executor:
                    futures = [
                        executor.submit(self._request_openai, prompt)
                        for prompt in batch
                    ]

                    for future in as_completed(futures):
                        response = future.result()
                        if response is not None:
                            result = (
                                response.output_text
                                if response.output_text is not None
                                else "NO CONTENT"
                            )
                            thinking = (
                                response.output[0].content
                                if response.output[0].content is not None
                                else "NO THINKING"
                            )
                            results.append({"content": result, "thinking": thinking})
                        else:
                            results.append(
                                {"content": "NO CONTENT", "thinking": "NO THINKING"}
                            )

                pointer += len(batch)
                pbar.update(len(batch))
        return results

    def _build_user_prompt(self, fields: dict[str, str]) -> str:
        res = "\n\n".join(
            [f"==== {field} ====\n{value}" for field, value in fields.items()]
        )
        return res

    def _build_prompt(self, fields, system_template) -> list[dict]:
        user_prompt = self._build_user_prompt(fields)
        return [
            {"role": "developer", "content": SYSTEM_TEMPLATES[system_template]},
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

    def _predict_task(self, patient_info, task: str) -> list[dict[str, str | None]]:
        assert task in SYSTEM_TEMPLATES, f"Task '{task}' does not exist."

        if isinstance(patient_info, pd.DataFrame):
            patient_info = [row for _, row in patient_info.iterrows()]
        elif not isinstance(patient_info, list):
            raise ValueError("patient_info must be a DataFrame or list of dict/Series")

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

        inputs = []
        for fields in all_fields:
            inputs.append(
                self._build_prompt(
                    fields,
                    task,
                )
            )

        results = self._generate(inputs)
        results = [{**res, "input": inputs[i][1]["content"]} for i, res in enumerate(results)]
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
            return regex.findall(
                r"<specialty>(.*?)</specialty>", specialty, flags=regex.DOTALL
            )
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

        results = self._predict_task(patient_info, "specialty_single")  # TODO

        results = [
            {**result, "content": self._parse_specialty(result["content"])}
            for result in results
        ]

        return results[0] if single else results

    def _parse_diagnosis(self, diagnosis: str | None) -> list[str] | None:
        if diagnosis is None:
            return None
        try:
            return regex.findall(
                r"<diagnosis>(.*?)</diagnosis>", diagnosis, flags=regex.DOTALL
            )
        except Exception as e:
            print(f"Error parsing diagnosis: {diagnosis}", f"{e}")
            return None

    def predict_diagnosis(
        self, patient_info
    ) -> list[dict[str, list[str]]] | dict[str, list[str]]:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MedLLM")
    parser.add_argument("task", type=str, choices=["triage", "specialty", "diagnosis"])
    parser.add_argument(
        "--model-name",
        type=str,
        default="gpt-5",
        help="Model name",
    )
    parser.add_argument(
        "-n",
        "--num-samples",
        type=int,
        default=None,
        help="Number of predictions",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["low", "medium", "high"],
        default="medium",
        help="Reasoning effort level",
    )
    parser.add_argument(
        "--col-suffix",
        type=str,
        default=None,
        help="Column suffix to use",
    )
    parser.add_argument(
        "--parallelism",
        type=int,
        default=4,
        help="Number of parallel requests",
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
        medllm.model_name.replace("-", "_").split("/")[-1].strip()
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
    while (
        (col_name in existing_cols)
        or (thinkings_col in existing_cols)
        or (inputs_col in existing_cols)
    ):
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

    merged_df = merged_df.merge(pred_df, on="stay_id", how="left")

    lock = FileLock(data_filename + ".lock", timeout=60)
    with lock:
        merged_df.to_csv(data_filename, index=False)

    print("Saved to: ", col_name)