import pandas as pd
from functions.LLM import generate_responses, separate_thinking
import ast

DEVICE_MAP = {"": "cuda:1"}

df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")

# df = df.head(5)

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
8. If a predicted diagnosis is not applicable, respond with <evaluation>NO ANSWER</evaluation>.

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


def judge_diagnoses(df, column_name):
    messages = df.apply(
        lambda x: [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt.format(
                    real_diag=x["specialty_primary_diagnosis"],
                    pred_diag_1=ast.literal_eval(x[column_name])[0],
                    pred_diag_2=ast.literal_eval(x[column_name])[1],
                    pred_diag_3=ast.literal_eval(x[column_name])[2],
                ),
            },
        ],
        axis=1,
    ).to_list()

    results = generate_responses(messages, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP)
    thinking_contents, output_contents = separate_thinking(results)
    output_contents = [parse_evaluation(evaluation) for evaluation in output_contents]
    return thinking_contents, output_contents


Qwen3_4B_General_thinking, df["judge_Qwen3_4B_diagnosis_general"] = judge_diagnoses(
    df, "Qwen3_4B_diagnosis_general"
)
Qwen3_4B_Clinical_thinking, df["judge_Qwen3_4B_diagnosis_clinical"] = judge_diagnoses(
    df, "Qwen3_4B_diagnosis_clinical"
)
Qwen3_8B_General_thinking, df["judge_Qwen3_8B_diagnosis_general"] = judge_diagnoses(
    df, "Qwen3_8B_diagnosis_general"
)
Qwen3_8B_Clinical_thinking, df["judge_Qwen3_8B_diagnosis_clinical"] = judge_diagnoses(
    df, "Qwen3_8B_diagnosis_clinical"
)

thinking_df = pd.DataFrame(
    {
        "stay_id": df["stay_id"],
        "judge_Qwen3_4B_diagnosis_general": df["judge_Qwen3_4B_diagnosis_general"],
        "judge_Qwen3_4B_diagnosis_general_thinking": Qwen3_4B_General_thinking,
        "judge_Qwen3_4B_diagnosis_clinical": df["judge_Qwen3_4B_diagnosis_clinical"],
        "judge_Qwen3_4B_diagnosis_clinical_thinking": Qwen3_4B_Clinical_thinking,
        "judge_Qwen3_8B_diagnosis_general": df["judge_Qwen3_8B_diagnosis_general"],
        "judge_Qwen3_8B_diagnosis_general_thinking": Qwen3_8B_General_thinking,
        "judge_Qwen3_8B_diagnosis_clinical": df["judge_Qwen3_8B_diagnosis_clinical"],
        "judge_Qwen3_8B_diagnosis_clinical_thinking": Qwen3_8B_Clinical_thinking,
    }
)

df.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)
thinking_df.to_csv("df_diagnosis_judge.csv", index=False)
