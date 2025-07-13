import pandas as pd
from functions.LLM import generate_responses, separate_thinking
import ast
import multiprocessing as mp
from functools import partial

# Load data
df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")

# DEBUG: Run on subset
DEBUG_ROWS = None
if DEBUG_ROWS is not None:
    df = df.head(DEBUG_ROWS)

try:
    thinking_df = pd.read_csv("df_diagnosis_judge.csv")
except FileNotFoundError:
    thinking_df = pd.DataFrame(columns=["stay_id"])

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


# Function to parse the evaluation from the <evaluation> tag
def parse_evaluation(evaluation):
    # Parse what's in between the <evaluation> and </evaluation> tags
    if evaluation == "NO OUTPUT":
        return ["NO OUTPUT"] * 3
    try:
        eval1 = evaluation.split("<evaluation>")[1].split("</evaluation>")[0]
        eval2 = evaluation.split("<evaluation>")[2].split("</evaluation>")[0]
        eval3 = evaluation.split("<evaluation>")[3].split("</evaluation>")[0]
        evaluation = [eval1, eval2, eval3]
        return evaluation
    except Exception as e:
        print(f"Error parsing evaluation: {evaluation}", f"{e}")
        return ["PARSING ERROR"] * 3


def judge_diagnoses_worker(column_name, gpu_id):
    device_map = {"": f"cuda:{gpu_id}"}
    
    # Reload data in each process
    df_local = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
    if DEBUG_ROWS is not None:
        df_local = df_local.head(DEBUG_ROWS)
    
    try:
        messages = df_local.apply(
            lambda x: [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": user_prompt.format(
                        real_diag=x["gt_diagnosis"],
                        pred_diag_1=ast.literal_eval(x[column_name])[0],
                        pred_diag_2=ast.literal_eval(x[column_name])[1],
                        pred_diag_3=ast.literal_eval(x[column_name])[2],
                    ),
                },
            ],
            axis=1,
        ).to_list()

        results = generate_responses(messages, model="Qwen/Qwen3-8B", device_map=device_map, batch_size=16)
        thinking_contents, output_contents = separate_thinking(results)
        output_contents = [parse_evaluation(evaluation) for evaluation in output_contents]
        
        return column_name, thinking_contents, output_contents
    except Exception as e:
        print(f"Error in worker for {column_name}: {e}")
        return column_name, None, None


def save_results(column_name, thinking_contents, output_contents):
    if thinking_contents is None or output_contents is None:
        return
    
    # Refresh the original dataframe to get the current state
    original_df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
    
    # Create results data with stay_id alignment
    results_data = pd.DataFrame({
        "stay_id": original_df["stay_id"],
        f"judge_{column_name}": pd.Series(output_contents)
    })
    
    # Refresh and merge with main dataframe
    full_df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
    full_df = full_df.merge(results_data, on="stay_id", how="left")
    
    # Refresh and update thinking dataframe
    try:
        thinking_df = pd.read_csv("df_diagnosis_judge.csv")
    except FileNotFoundError:
        thinking_df = pd.DataFrame(columns=["stay_id"])
    
    thinking_data = pd.DataFrame(
        {
            "stay_id": original_df["stay_id"],
            f"judge_{column_name}": pd.Series(output_contents),
            f"judge_{column_name}_thinking": pd.Series(thinking_contents),
        }
    )
    thinking_df = thinking_df.merge(thinking_data, on="stay_id", how="outer")
    
    # Save results
    full_df.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)
    thinking_df.to_csv("df_diagnosis_judge.csv", index=False)


if __name__ == "__main__":
    # Define the columns and their corresponding GPU assignments
    judge_tasks = [
        # ("Qwen3_4B_diagnosis_general", 0),
        # ("Qwen3_4B_diagnosis_clinical", 1),
        # ("Qwen3_8B_diagnosis_general", 2),
        # ("Qwen3_8B_diagnosis_clinical", 3),
        ("rag_Qwen3_8B_diagnosis_general", 4),
        ("rag_Qwen3_8B_diagnosis_clinical", 5),
    ]
    
    # Use multiprocessing to run judges in parallel
    with mp.Pool(processes=4) as pool:
        # Submit all tasks
        async_results = []
        for column_name, gpu_id in judge_tasks:
            print(f"Starting judge for {column_name} on GPU {gpu_id}")
            result = pool.apply_async(judge_diagnoses_worker, (column_name, gpu_id))
            async_results.append(result)
        
        # Collect results and save as they complete
        for i, async_result in enumerate(async_results):
            try:
                column_name, thinking_contents, output_contents = async_result.get()
                if thinking_contents is not None and output_contents is not None:
                    save_results(column_name, thinking_contents, output_contents)
                    print(f"Completed and saved results for {column_name}")
                else:
                    print(f"Failed to get results for {column_name}")
            except Exception as e:
                print(f"Exception occurred while processing {judge_tasks[i][0]}: {e}")
    
    print("All judge tasks completed")
