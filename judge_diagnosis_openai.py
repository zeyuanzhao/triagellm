from dotenv import load_dotenv

load_dotenv()

from datetime import datetime
import pandas as pd
import ast
import json
import sys
from openai import OpenAI
from judge_diagnosis import parse_evaluation

client = OpenAI()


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

    filename = f"judge_diagnosis_{column_name}.jsonl"
    with open(filename, "w") as f:
        for row in df.itertuples(index=False):
            try:
                real_diag = ast.literal_eval(getattr(row, "gt_diagnosis"))
                pred_diag = ast.literal_eval(getattr(row, column_name))
                if len(pred_diag) != 3:
                    print(f"Incorrect predicted diagnosis: ", pred_diag)
                entry = {
                    "custom_id": column_name + "." + str(getattr(row, "stay_id")),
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
    return filename


def start_batch(filename):
    with open(filename, "rb") as f:
        batch_input_file = client.files.create(
            file=f,
            purpose="batch",
        )
    batch_input_file_id = batch_input_file.id
    response = client.batches.create(
        input_file_id=batch_input_file_id,
        endpoint="/v1/responses",
        completion_window="24h",
        metadata={
            "description": "Judging diagnoses: " + filename,
        },
    )
    return response


def create_batches():
    df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")

    DEBUG_ROWS = None
    if DEBUG_ROWS is not None:
        df = df.head(DEBUG_ROWS)

    filename_Qwen3_4B_diagnosis_general = create_batch(df, "Qwen3_4B_diagnosis_general")
    filename_Qwen3_4B_diagnosis_clinical = create_batch(
        df, "Qwen3_4B_diagnosis_clinical"
    )
    filename_Qwen3_8B_diagnosis_general = create_batch(df, "Qwen3_8B_diagnosis_general")
    filename_Qwen3_8B_diagnosis_clinical = create_batch(
        df, "Qwen3_8B_diagnosis_clinical"
    )
    filename_rag_Qwen3_8B_diagnosis_general = create_batch(
        df, "rag_Qwen3_8B_diagnosis_general"
    )
    filename_rag_Qwen3_8B_diagnosis_clinical = create_batch(
        df, "rag_Qwen3_8B_diagnosis_clinical"
    )
    print("Created batch files:")
    print(filename_Qwen3_4B_diagnosis_general)
    print(filename_Qwen3_4B_diagnosis_clinical)
    print(filename_Qwen3_8B_diagnosis_general)
    print(filename_Qwen3_8B_diagnosis_clinical)
    print(filename_rag_Qwen3_8B_diagnosis_general)
    print(filename_rag_Qwen3_8B_diagnosis_clinical)


def start_batches():
    # batch_Qwen3_4B_diagnosis_general = start_batch(
    #     "judge_diagnosis_Qwen3_4B_diagnosis_general.jsonl"
    # )
    # batch_Qwen3_4B_diagnosis_clinical = start_batch(
    #     "judge_diagnosis_Qwen3_4B_diagnosis_clinical.jsonl"
    # )
    # batch_Qwen3_8B_diagnosis_general = start_batch(
    #     "judge_diagnosis_Qwen3_8B_diagnosis_general.jsonl"
    # )
    # batch_Qwen3_8B_diagnosis_clinical = start_batch(
    #     "judge_diagnosis_Qwen3_8B_diagnosis_clinical.jsonl"
    # )
    # batch_rag_Qwen3_8B_diagnosis_general = start_batch(
    #     "judge_diagnosis_rag_Qwen3_8B_diagnosis_general.jsonl"
    # )
    batch_rag_Qwen3_8B_diagnosis_clinical = start_batch(
        "judge_diagnosis_rag_Qwen3_8B_diagnosis_clinical.jsonl"
    )

    batch_Qwen3_4B_diagnosis_general = None
    batch_Qwen3_4B_diagnosis_clinical = None
    batch_Qwen3_8B_diagnosis_general = None
    batch_Qwen3_8B_diagnosis_clinical = None
    batch_rag_Qwen3_8B_diagnosis_general = None
    # batch_rag_Qwen3_8B_diagnosis_clinical = None

    with open("judge_diagnosis_batches.json", "r+") as f:
        existing_data = json.load(f)
        f.seek(0)
        json.dump(
            {
                "Qwen3_4B_diagnosis_general": (
                    batch_Qwen3_4B_diagnosis_general.to_json()
                    if batch_Qwen3_4B_diagnosis_general
                    else existing_data.get("Qwen3_4B_diagnosis_general", "{}")
                ),
                "Qwen3_4B_diagnosis_clinical": (
                    batch_Qwen3_4B_diagnosis_clinical.to_json()
                    if batch_Qwen3_4B_diagnosis_clinical
                    else existing_data.get("Qwen3_4B_diagnosis_clinical", "{}")
                ),
                "Qwen3_8B_diagnosis_general": (
                    batch_Qwen3_8B_diagnosis_general.to_json()
                    if batch_Qwen3_8B_diagnosis_general
                    else existing_data.get("Qwen3_8B_diagnosis_general", "{}")
                ),
                "Qwen3_8B_diagnosis_clinical": (
                    batch_Qwen3_8B_diagnosis_clinical.to_json()
                    if batch_Qwen3_8B_diagnosis_clinical
                    else existing_data.get("Qwen3_8B_diagnosis_clinical", "{}")
                ),
                "rag_Qwen3_8B_diagnosis_general": (
                    batch_rag_Qwen3_8B_diagnosis_general.to_json()
                    if batch_rag_Qwen3_8B_diagnosis_general
                    else existing_data.get("rag_Qwen3_8B_diagnosis_general", "{}")
                ),
                "rag_Qwen3_8B_diagnosis_clinical": (
                    batch_rag_Qwen3_8B_diagnosis_clinical.to_json()
                    if batch_rag_Qwen3_8B_diagnosis_clinical
                    else existing_data.get("rag_Qwen3_8B_diagnosis_clinical", "{}")
                ),
            },
            f,
            indent=2,
        )
        f.truncate()


def process_batches(download=False):
    with open("judge_diagnosis_batches.json", "r") as f:
        batches = json.load(f)
    for name, batch in batches.items():
        batch = json.loads(batch)
        print(f"Processing batch: {name}")
        batch_id = batch["id"]
        response = client.batches.retrieve(batch_id)
        batches[name] = response.to_json()
        print(f"Batch {name}. Status: {response.status}. Completed: {response.request_counts.completed} / {response.request_counts.total}") # type: ignore
        if response.status != "completed" or download == False:
            continue
        print(f"Batch {name} completed. Processing results...")
        output_file_id = response.output_file_id
        if output_file_id is None:
            print(f"No output file for batch {name}.")
            continue
        output_file = client.files.content(output_file_id).text
        output_filename = f"judge_diagnosis_output_{name}.jsonl"
        with open(output_filename, "w") as f:
            f.write(output_file)
        print(f"Results saved to {output_filename}")
    with open("judge_diagnosis_batches.json", "w") as f:
        json.dump(batches, f, indent=2)


def merge_data(filename):
    results = pd.read_json(filename, lines=True)
    df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
    for result in results.itertuples(index=False):
        column_name = "judge_GPT41_" + str(result.custom_id).split(".")[0]
        stay_id = int(str(result.custom_id).split(".")[1])
        output = result.response["body"]["output"][0]["content"][0]["text"]  # type: ignore
        parsed_output = str(parse_evaluation(output))
        df.loc[df["stay_id"] == stay_id, column_name] = parsed_output
    df.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)


def cancel_batch(batch_id):
    try:
        response = client.batches.cancel(batch_id)
        print(f"Batch {batch_id} cancelled successfully.")
    except Exception as e:
        print(f"Error cancelling batch {batch_id}: {e}")


def list_batches():
    try:
        batches = client.batches.list()
        for batch in batches.data:
            print(
                f"Batch ID: {batch.id}, Status: {batch.status}, Started: {datetime.utcfromtimestamp(batch.created_at)}, Completed: {datetime.utcfromtimestamp(batch.completed_at) if batch.completed_at else 'N/A'}"
            )
    except Exception as e:
        print(f"Error listing batches: {e}")


if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else "create_batches"
    if method == "create_batches":
        create_batches()
    elif method == "start_batches":
        start_batches()
    elif method == "process_batches":
        download = False
        if len(sys.argv) > 2 and sys.argv[2] == "--download":
            download = True
        process_batches(download=download)
    elif method == "merge_data":
        if len(sys.argv) < 3:
            print("Please provide the filename to merge data.")
            sys.exit(1)
        merge_data(sys.argv[2])
    elif method == "cancel_batch":
        if len(sys.argv) < 3:
            print("Please provide the batch ID to cancel.")
            sys.exit(1)
        cancel_batch(sys.argv[2])
    elif method == "list_batches":
        list_batches()
