from dotenv import load_dotenv

load_dotenv()

import pandas as pd
import ast
import json
import sys
from openai import OpenAI


def create_batch(df, column_name):
    system_prompt = """You are an experienced healthcare professional with expertise in medical and clinical domains.

    Task: Evaluate the accuracy of 3 predicted diagnoses against a patient's real diagnoses.

    Instructions:
    1. You will be given a patient's real diagnoses and 3 predicted diagnoses.
    2. For each of the predicted diagnoses, determine if it matches with any of the real diagnoses.
    3. A predicted diagnosis is considered correct if it means the same as one of the real diagnoses, or if it falls under a broad category of one of the real diagnoses.
    4. If either condition in 3 is met, respond with True; otherwise, respond with False.
    5. Respond with the evaluations in <evaluation> tags.
    6. There should be one evaluation per <evaluation> tag, which should be separated by one newline.
    7. The order of the evaluations should match the order of the predicted diagnoses.
    8. If a groundtruth diagnosis is invalid or not applicable, respond with <evaluation>NO ANSWER</evaluation>.

    Example response:
    <evaluation>[boolean]</evaluation>
    <evaluation>[boolean]</evaluation>
    <evaluation>[boolean]</evaluation>
    """
    user_prompt = """Real diagnoses:
    {real_diag}
    ====
    Predicted diagnosis 1: {pred_diag_1}
    Predicted diagnosis 2: {pred_diag_2}
    Predicted diagnosis 3: {pred_diag_3}
    """

    client = OpenAI()

    with open(f"judge_diagnosis_{column_name}.jsonl", "w") as f:
        for row in df.itertuples(index=False):
            try:
                real_diag = ast.literal_eval(getattr(row, "gt_diagnosis"))
                pred_diag = ast.literal_eval(getattr(row, column_name))
                if len(pred_diag) != 3:
                    print(f"Incorrect predicted diagnosis: ", pred_diag)
                entry = {
                    "custom_id": getattr(row, "stay_id"),
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {
                        "model": "gpt-4.1-2025-04-14",
                        "input": [
                            {"role": "developer", "content": system_prompt},
                            {
                                "role": "user",
                                "content": user_prompt.format(
                                    real_diag=real_diag,
                                    pred_diag_1=pred_diag[0],
                                    pred_diag_2=pred_diag[1],
                                    pred_diag_3=pred_diag[2],
                                ),
                            },
                        ],
                    },
                }
                f.write(json.dumps(entry) + "\n")

            except Exception as e:
                print(f"Error processing row {getattr(row, 'stay_id')}: {e}")


def create_batches():
    df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")

    DEBUG_ROWS = None
    if DEBUG_ROWS is not None:
        df = df.head(DEBUG_ROWS)

    batch_Qwen3_4B_diagnosis_general = create_batch(df, "Qwen3_4B_diagnosis_general")
    batch_Qwen3_4B_diagnosis_clinical = create_batch(df, "Qwen3_4B_diagnosis_clinical")
    batch_Qwen3_8B_diagnosis_general = create_batch(df, "Qwen3_8B_diagnosis_general")
    batch_Qwen3_8B_diagnosis_clinical = create_batch(df, "Qwen3_8B_diagnosis_clinical")


def process_batch(batch_id):
    pass


if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else "create_batch"
    if method == "create_batch":
        create_batches()
    elif method == "process_batch":
        batch_id = int(sys.argv[2])
        process_batch(batch_id)
