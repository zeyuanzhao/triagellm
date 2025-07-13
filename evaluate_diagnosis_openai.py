import pandas as pd
import ast

df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
specialties = pd.read_csv("MIMIC-IV-Ext-Specialty.csv")["gt_specialty"]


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


df["judge_GPT41_Qwen3_4B_diagnosis_general"] = df[
    "judge_GPT41_Qwen3_4B_diagnosis_general"
].apply(convert_list)
df["judge_GPT41_Qwen3_4B_diagnosis_clinical"] = df[
    "judge_GPT41_Qwen3_4B_diagnosis_clinical"
].apply(convert_list)

df["judge_GPT41_Qwen3_8B_diagnosis_general"] = df[
    "judge_GPT41_Qwen3_8B_diagnosis_general"
].apply(convert_list)
df["judge_GPT41_Qwen3_8B_diagnosis_clinical"] = df[
    "judge_GPT41_Qwen3_8B_diagnosis_clinical"
].apply(convert_list)

df["judge_GPT41_rag_Qwen3_8B_diagnosis_general"] = df[
    "judge_GPT41_rag_Qwen3_8B_diagnosis_general"
].apply(convert_list)
df["judge_GPT41_rag_Qwen3_8B_diagnosis_clinical"] = df[
    "judge_GPT41_rag_Qwen3_8B_diagnosis_clinical"
].apply(convert_list)

df["gt_specialty"] = specialties.apply(convert_list)

df["eval_strict_GPT41_Qwen3_4B_diagnosis_general"] = df.apply(
    lambda x: evaluate_strict_diagnosis(
        x["judge_GPT41_Qwen3_4B_diagnosis_general"],
        len([specialty for specialty in x["gt_specialty"] if specialty != "NO ANSWER"]),
    ),
    axis=1,
)
df["eval_strict_GPT41_Qwen3_4B_diagnosis_clinical"] = df.apply(
    lambda x: evaluate_strict_diagnosis(
        x["judge_GPT41_Qwen3_4B_diagnosis_clinical"],
        len([specialty for specialty in x["gt_specialty"] if specialty != "NO ANSWER"]),
    ),
    axis=1,
)
df["eval_strict_GPT41_Qwen3_8B_diagnosis_general"] = df.apply(
    lambda x: evaluate_strict_diagnosis(
        x["judge_GPT41_Qwen3_8B_diagnosis_general"],
        len([specialty for specialty in x["gt_specialty"] if specialty != "NO ANSWER"]),
    ),
    axis=1,
)
df["eval_strict_GPT41_Qwen3_8B_diagnosis_clinical"] = df.apply(
    lambda x: evaluate_strict_diagnosis(
        x["judge_GPT41_Qwen3_8B_diagnosis_clinical"],
        len([specialty for specialty in x["gt_specialty"] if specialty != "NO ANSWER"]),
    ),
    axis=1,
)
df["eval_strict_GPT41_rag_Qwen3_8B_diagnosis_general"] = df.apply(
    lambda x: evaluate_strict_diagnosis(
        x["judge_GPT41_rag_Qwen3_8B_diagnosis_general"],
        len([specialty for specialty in x["gt_specialty"] if specialty != "NO ANSWER"]),
    ),
    axis=1,
)
df["eval_strict_GPT41_rag_Qwen3_8B_diagnosis_clinical"] = df.apply(
    lambda x: evaluate_strict_diagnosis(
        x["judge_GPT41_rag_Qwen3_8B_diagnosis_clinical"],
        len([specialty for specialty in x["gt_specialty"] if specialty != "NO ANSWER"]),
    ),
    axis=1,
)
df["eval_overlap_GPT41_Qwen3_4B_diagnosis_general"] = df.apply(
    lambda x: evaluate_overlap_diagnosis(x["judge_GPT41_Qwen3_4B_diagnosis_general"]),
    axis=1,
)
df["eval_overlap_GPT41_Qwen3_4B_diagnosis_clinical"] = df.apply(
    lambda x: evaluate_overlap_diagnosis(x["judge_GPT41_Qwen3_4B_diagnosis_clinical"]),
    axis=1,
)
df["eval_overlap_GPT41_Qwen3_8B_diagnosis_general"] = df.apply(
    lambda x: evaluate_overlap_diagnosis(x["judge_GPT41_Qwen3_8B_diagnosis_general"]),
    axis=1,
)
df["eval_overlap_GPT41_Qwen3_8B_diagnosis_clinical"] = df.apply(
    lambda x: evaluate_overlap_diagnosis(x["judge_GPT41_Qwen3_8B_diagnosis_clinical"]),
    axis=1,
)
df["eval_overlap_GPT41_rag_Qwen3_8B_diagnosis_general"] = df.apply(
    lambda x: evaluate_overlap_diagnosis(
        x["judge_GPT41_rag_Qwen3_8B_diagnosis_general"]
    ),
    axis=1,
)
df["eval_overlap_GPT41_rag_Qwen3_8B_diagnosis_clinical"] = df.apply(
    lambda x: evaluate_overlap_diagnosis(
        x["judge_GPT41_rag_Qwen3_8B_diagnosis_clinical"]
    ),
    axis=1,
)

df.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)
df.dropna(
    subset=[
        "eval_strict_GPT41_Qwen3_4B_diagnosis_general",
        "eval_strict_GPT41_Qwen3_4B_diagnosis_clinical",
        "eval_strict_GPT41_Qwen3_8B_diagnosis_general",
        "eval_strict_GPT41_Qwen3_8B_diagnosis_clinical",
        "eval_strict_GPT41_rag_Qwen3_8B_diagnosis_general",
        "eval_strict_GPT41_rag_Qwen3_8B_diagnosis_clinical",
        "eval_overlap_GPT41_Qwen3_4B_diagnosis_general",
        "eval_overlap_GPT41_Qwen3_4B_diagnosis_clinical",
        "eval_overlap_GPT41_Qwen3_8B_diagnosis_general",
        "eval_overlap_GPT41_Qwen3_8B_diagnosis_clinical",
        "eval_overlap_GPT41_rag_Qwen3_8B_diagnosis_general",
        "eval_overlap_GPT41_rag_Qwen3_8B_diagnosis_clinical",
    ]
)

strict_accuracy_GPT41_Qwen3_4B_diagnosis_general = df[
    "eval_strict_GPT41_Qwen3_4B_diagnosis_general"
].mean()
strict_accuracy_GPT41_Qwen3_4B_diagnosis_clinical = df[
    "eval_strict_GPT41_Qwen3_4B_diagnosis_clinical"
].mean()
strict_accuracy_GPT41_Qwen3_8B_diagnosis_general = df[
    "eval_strict_GPT41_Qwen3_8B_diagnosis_general"
].mean()
strict_accuracy_GPT41_Qwen3_8B_diagnosis_clinical = df[
    "eval_strict_GPT41_Qwen3_8B_diagnosis_clinical"
].mean()
strict_accuracy_GPT41_rag_Qwen3_8B_diagnosis_general = df[
    "eval_strict_GPT41_rag_Qwen3_8B_diagnosis_general"
].mean()
strict_accuracy_GPT41_rag_Qwen3_8B_diagnosis_clinical = df[
    "eval_strict_GPT41_rag_Qwen3_8B_diagnosis_clinical"
].mean()
overlap_accuracy_GPT41_Qwen3_4B_diagnosis_general = df[
    "eval_overlap_GPT41_Qwen3_4B_diagnosis_general"
].mean()
overlap_accuracy_GPT41_Qwen3_4B_diagnosis_clinical = df[
    "eval_overlap_GPT41_Qwen3_4B_diagnosis_clinical"
].mean()
overlap_accuracy_GPT41_Qwen3_8B_diagnosis_general = df[
    "eval_overlap_GPT41_Qwen3_8B_diagnosis_general"
].mean()
overlap_accuracy_GPT41_Qwen3_8B_diagnosis_clinical = df[
    "eval_overlap_GPT41_Qwen3_8B_diagnosis_clinical"
].mean()
overlap_accuracy_GPT41_rag_Qwen3_8B_diagnosis_general = df[
    "eval_overlap_GPT41_rag_Qwen3_8B_diagnosis_general"
].mean()
overlap_accuracy_GPT41_rag_Qwen3_8B_diagnosis_clinical = df[
    "eval_overlap_GPT41_rag_Qwen3_8B_diagnosis_clinical"
].mean()

with open("results-diagnosis-openai.txt", "w") as f:
    f.write(
        f"""Diagnosis Evaluation Results
Strict Accuracy GPT-4.1 Qwen3-4B General: {strict_accuracy_GPT41_Qwen3_4B_diagnosis_general:.4f}
Strict Accuracy GPT-4.1 Qwen3-4B Clinical: {strict_accuracy_GPT41_Qwen3_4B_diagnosis_clinical:.4f}
Overlap Accuracy GPT-4.1 Qwen3-4B General: {overlap_accuracy_GPT41_Qwen3_4B_diagnosis_general:.4f}
Overlap Accuracy GPT-4.1 Qwen3-4B Clinical: {overlap_accuracy_GPT41_Qwen3_4B_diagnosis_clinical:.4f}
Strict Accuracy GPT-4.1 Qwen3-8B General: {strict_accuracy_GPT41_Qwen3_8B_diagnosis_general:.4f}
Strict Accuracy GPT-4.1 Qwen3-8B Clinical: {strict_accuracy_GPT41_Qwen3_8B_diagnosis_clinical:.4f}
Overlap Accuracy GPT-4.1 Qwen3-8B General: {overlap_accuracy_GPT41_Qwen3_8B_diagnosis_general:.4f}
Overlap Accuracy GPT-4.1 Qwen3-8B Clinical: {overlap_accuracy_GPT41_Qwen3_8B_diagnosis_clinical:.4f}
Strict Accuracy GPT-4.1 RAG Qwen3-8B General: {strict_accuracy_GPT41_rag_Qwen3_8B_diagnosis_general:.4f}
Strict Accuracy GPT-4.1 RAG Qwen3-8B Clinical: {strict_accuracy_GPT41_rag_Qwen3_8B_diagnosis_clinical:.4f}
Overlap Accuracy GPT-4.1 RAG Qwen3-8B General: {overlap_accuracy_GPT41_rag_Qwen3_8B_diagnosis_general:.4f}
Overlap Accuracy GPT-4.1 RAG Qwen3-8B Clinical: {overlap_accuracy_GPT41_rag_Qwen3_8B_diagnosis_clinical:.4f}
"""
    )
