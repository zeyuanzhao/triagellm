import pandas as pd
import ast

df = pd.read_csv("MIMIC-IV-Ext-Diagnosis-evaluation.csv")


def convert_list(results):
    return ast.literal_eval(results) if isinstance(results, str) else results


def evaluate_strict_diagnosis(results, num_groundtruths):
    correct = min(results.count("True"), num_groundtruths)
    return (
        correct / min(len(results), num_groundtruths)
        if num_groundtruths > 0
        else float("nan")
    )


def evaluate_overlap_diagnosis(results):
    return results.count("True") > 0


df["judge_Qwen3_4B_General"] = df["judge_Qwen3_4B_General"].apply(convert_list)
df["judge_Qwen3_4B_Clinical"] = df["judge_Qwen3_4B_Clinical"].apply(convert_list)
df["specialty_primary_diagnosis"] = df["specialty_primary_diagnosis"].apply(
    convert_list
)

df["evaluate_strict_Qwen3_4B_General"] = df.apply(
    lambda x: evaluate_strict_diagnosis(
        x["judge_Qwen3_4B_General"],
        len(
            [
                specialty
                for specialty in x["specialty_primary_diagnosis"]
                if specialty != "NO ANSWER"
            ]
        ),
    ),
    axis=1,
)
df["evaluate_strict_Qwen3_4B_Clinical"] = df.apply(
    lambda x: evaluate_strict_diagnosis(
        x["judge_Qwen3_4B_Clinical"],
        len(
            [
                specialty
                for specialty in x["specialty_primary_diagnosis"]
                if specialty != "NO ANSWER"
            ]
        ),
    ),
    axis=1,
)
df["evaluate_overlap_Qwen3_4B_General"] = df.apply(
    lambda x: evaluate_overlap_diagnosis(x["judge_Qwen3_4B_General"]), axis=1
)
df["evaluate_overlap_Qwen3_4B_Clinical"] = df.apply(
    lambda x: evaluate_overlap_diagnosis(x["judge_Qwen3_4B_Clinical"]), axis=1
)

df.to_csv("MIMIC-IV-Ext-Diagnosis-evaluation.csv", index=False)
df.dropna(
    subset=["evaluate_strict_Qwen3_4B_General", "evaluate_strict_Qwen3_4B_Clinical"]
)

strict_accuracy_General = df["evaluate_strict_Qwen3_4B_General"].mean()
strict_accuracy_Clinical = df["evaluate_strict_Qwen3_4B_Clinical"].mean()
overlap_accuracy_General = df["evaluate_overlap_Qwen3_4B_General"].mean()
overlap_accuracy_Clinical = df["evaluate_overlap_Qwen3_4B_Clinical"].mean()

with open("diagnosis-results.txt", "w") as f:
    f.write("Diagnosis Evaluation Results\n")
    f.write(
        "Strict Accuracy Qwen3-4B General: {:.4f}\n".format(strict_accuracy_General)
    )
    f.write(
        "Strict Accuracy Qwen3-4B Clinical: {:.4f}\n".format(strict_accuracy_Clinical)
    )
    f.write(
        "Overlap Accuracy Qwen3-4B General: {:.4f}\n".format(overlap_accuracy_General)
    )
    f.write(
        "Overlap Accuracy Qwen3-4B Clinical: {:.4f}\n".format(overlap_accuracy_Clinical)
    )
