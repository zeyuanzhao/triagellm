import pandas as pd

df = pd.read_csv("MIMIC-IV-Ext-Triage.csv")


def evaluate_triage_strict(groundtruth, prediction):
    return groundtruth == prediction


def evaluate_triage_range(groundtruth, prediction):
    return (groundtruth == prediction) or (
        (groundtruth == prediction - 1) and (prediction != 0)
    )


def difference(groundtruth, prediction):
    return prediction - groundtruth


# Strict evaluation columns
df["strict_eval_Qwen3_4B_triage_general"] = df.apply(
    lambda row: evaluate_triage_strict(row["gt_triage"], row["Qwen3_4B_triage_general"]), axis=1
)
df["strict_eval_Qwen3_4B_triage_clinical"] = df.apply(
    lambda row: evaluate_triage_strict(row["gt_triage"], row["Qwen3_4B_triage_clinical"]), axis=1
)
df["strict_eval_Qwen3_8B_triage_general"] = df.apply(
    lambda row: evaluate_triage_strict(row["gt_triage"], row["Qwen3_8B_triage_general"]), axis=1
)
df["strict_eval_Qwen3_8B_triage_clinical"] = df.apply(
    lambda row: evaluate_triage_strict(row["gt_triage"], row["Qwen3_8B_triage_clinical"]), axis=1
)
df["strict_eval_Qwen3_32B_triage_general"] = df.apply(
    lambda row: evaluate_triage_strict(row["gt_triage"], row["Qwen3_32B_triage_general"]), axis=1
)
df["strict_eval_Qwen3_32B_triage_clinical"] = df.apply(
    lambda row: evaluate_triage_strict(row["gt_triage"], row["Qwen3_32B_triage_clinical"]), axis=1
)
df["strict_eval_rag_Qwen3_8B_triage_general"] = df.apply(
    lambda row: evaluate_triage_strict(row["gt_triage"], row["rag_Qwen3_8B_triage_general"]), axis=1
)
df["strict_eval_rag_Qwen3_8B_triage_clinical"] = df.apply(
    lambda row: evaluate_triage_strict(row["gt_triage"], row["rag_Qwen3_8B_triage_clinical"]), axis=1
)

# Range evaluation columns
df["range_eval_Qwen3_4B_triage_general"] = df.apply(
    lambda row: evaluate_triage_range(row["gt_triage"], row["Qwen3_4B_triage_general"]), axis=1
)
df["range_eval_Qwen3_4B_triage_clinical"] = df.apply(
    lambda row: evaluate_triage_range(row["gt_triage"], row["Qwen3_4B_triage_clinical"]), axis=1
)
df["range_eval_Qwen3_8B_triage_general"] = df.apply(
    lambda row: evaluate_triage_range(row["gt_triage"], row["Qwen3_8B_triage_general"]), axis=1
)
df["range_eval_Qwen3_8B_triage_clinical"] = df.apply(
    lambda row: evaluate_triage_range(row["gt_triage"], row["Qwen3_8B_triage_clinical"]), axis=1
)
df["range_eval_Qwen3_32B_triage_general"] = df.apply(
    lambda row: evaluate_triage_range(row["gt_triage"], row["Qwen3_32B_triage_general"]), axis=1
)
df["range_eval_Qwen3_32B_triage_clinical"] = df.apply(
    lambda row: evaluate_triage_range(row["gt_triage"], row["Qwen3_32B_triage_clinical"]), axis=1
)
df["range_eval_rag_Qwen3_8B_triage_general"] = df.apply(
    lambda row: evaluate_triage_range(row["gt_triage"], row["rag_Qwen3_8B_triage_general"]), axis=1
)
df["range_eval_rag_Qwen3_8B_triage_clinical"] = df.apply(
    lambda row: evaluate_triage_range(row["gt_triage"], row["rag_Qwen3_8B_triage_clinical"]), axis=1
)

# Difference columns
df["difference_Qwen3_4B_triage_general"] = df.apply(
    lambda row: difference(row["gt_triage"], row["Qwen3_4B_triage_general"]), axis=1
)
df["difference_Qwen3_4B_triage_clinical"] = df.apply(
    lambda row: difference(row["gt_triage"], row["Qwen3_4B_triage_clinical"]), axis=1
)
df["difference_Qwen3_8B_triage_general"] = df.apply(
    lambda row: difference(row["gt_triage"], row["Qwen3_8B_triage_general"]), axis=1
)
df["difference_Qwen3_8B_triage_clinical"] = df.apply(
    lambda row: difference(row["gt_triage"], row["Qwen3_8B_triage_clinical"]), axis=1
)
df["difference_Qwen3_32B_triage_general"] = df.apply(
    lambda row: difference(row["gt_triage"], row["Qwen3_32B_triage_general"]), axis=1
)
df["difference_Qwen3_32B_triage_clinical"] = df.apply(
    lambda row: difference(row["gt_triage"], row["Qwen3_32B_triage_clinical"]), axis=1
)
df["difference_rag_Qwen3_8B_triage_general"] = df.apply(
    lambda row: difference(row["gt_triage"], row["rag_Qwen3_8B_triage_general"]), axis=1
)
df["difference_rag_Qwen3_8B_triage_clinical"] = df.apply(
    lambda row: difference(row["gt_triage"], row["rag_Qwen3_8B_triage_clinical"]), axis=1
)

df.to_csv("MIMIC-IV-Ext-Triage.csv", index=False)

strict_accuracy_Qwen3_4B_triage_general = df["strict_eval_Qwen3_4B_triage_general"].mean()
strict_accuracy_Qwen3_4B_triage_clinical = df["strict_eval_Qwen3_4B_triage_clinical"].mean()
strict_accuracy_Qwen3_8B_triage_general = df["strict_eval_Qwen3_8B_triage_general"].mean()
strict_accuracy_Qwen3_8B_triage_clinical = df["strict_eval_Qwen3_8B_triage_clinical"].mean()
strict_accuracy_Qwen3_32B_triage_general = df["strict_eval_Qwen3_32B_triage_general"].mean()
strict_accuracy_Qwen3_32B_triage_clinical = df["strict_eval_Qwen3_32B_triage_clinical"].mean()
strict_accuracy_rag_Qwen3_8B_triage_general = df["strict_eval_rag_Qwen3_8B_triage_general"].mean()
strict_accuracy_rag_Qwen3_8B_triage_clinical = df["strict_eval_rag_Qwen3_8B_triage_clinical"].mean()

range_accuracy_Qwen3_4B_triage_general = df["range_eval_Qwen3_4B_triage_general"].mean()
range_accuracy_Qwen3_4B_triage_clinical = df["range_eval_Qwen3_4B_triage_clinical"].mean()
range_accuracy_Qwen3_8B_triage_general = df["range_eval_Qwen3_8B_triage_general"].mean()
range_accuracy_Qwen3_8B_triage_clinical = df["range_eval_Qwen3_8B_triage_clinical"].mean()
range_accuracy_Qwen3_32B_triage_general = df["range_eval_Qwen3_32B_triage_general"].mean()
range_accuracy_Qwen3_32B_triage_clinical = df["range_eval_Qwen3_32B_triage_clinical"].mean()
range_accuracy_rag_Qwen3_8B_triage_general = df["range_eval_rag_Qwen3_8B_triage_general"].mean()
range_accuracy_rag_Qwen3_8B_triage_clinical = df["range_eval_rag_Qwen3_8B_triage_clinical"].mean()

mean_difference_Qwen3_4B_general = df["difference_Qwen3_4B_triage_general"].mean()
mean_difference_Qwen3_4B_clinical = df["difference_Qwen3_4B_triage_clinical"].mean()
mean_difference_Qwen3_8B_general = df["difference_Qwen3_8B_triage_general"].mean()
mean_difference_Qwen3_8B_clinical = df["difference_Qwen3_8B_triage_clinical"].mean()
mean_difference_Qwen3_32B_general = df["difference_Qwen3_32B_triage_general"].mean()
mean_difference_Qwen3_32B_clinical = df["difference_Qwen3_32B_triage_clinical"].mean()
mean_difference_rag_Qwen3_8B_general = df["difference_rag_Qwen3_8B_triage_general"].mean()
mean_difference_rag_Qwen3_8B_clinical = df["difference_rag_Qwen3_8B_triage_clinical"].mean()

dist_difference_Qwen3_4B_general = df["difference_Qwen3_4B_triage_general"].value_counts().sort_index()
dist_difference_Qwen3_4B_clinical = df["difference_Qwen3_4B_triage_clinical"].value_counts().sort_index()
dist_difference_Qwen3_8B_general = df["difference_Qwen3_8B_triage_general"].value_counts().sort_index()
dist_difference_Qwen3_8B_clinical = df["difference_Qwen3_8B_triage_clinical"].value_counts().sort_index()
dist_difference_Qwen3_32B_general = df["difference_Qwen3_32B_triage_general"].value_counts().sort_index()
dist_difference_Qwen3_32B_clinical = df["difference_Qwen3_32B_triage_clinical"].value_counts().sort_index()
dist_difference_rag_Qwen3_8B_general = df["difference_rag_Qwen3_8B_triage_general"].value_counts().sort_index()
dist_difference_rag_Qwen3_8B_clinical = df["difference_rag_Qwen3_8B_triage_clinical"].value_counts().sort_index()

sigma_Qwen3_4B_general = df["difference_Qwen3_4B_triage_general"].std()
sigma_Qwen3_4B_clinical = df["difference_Qwen3_4B_triage_clinical"].std()
sigma_Qwen3_8B_general = df["difference_Qwen3_8B_triage_general"].std()
sigma_Qwen3_8B_clinical = df["difference_Qwen3_8B_triage_clinical"].std()
sigma_Qwen3_32B_general = df["difference_Qwen3_32B_triage_general"].std()
sigma_Qwen3_32B_clinical = df["difference_Qwen3_32B_triage_clinical"].std()
sigma_rag_Qwen3_8B_general = df["difference_rag_Qwen3_8B_triage_general"].std()
sigma_rag_Qwen3_8B_clinical = df["difference_rag_Qwen3_8B_triage_clinical"].std()

with open("results-triage.txt", "w") as f:
    f.write(
        "Triage Evaluation Results\n"
        "(Difference = Prediction - Ground Truth)\n"
        "\nQwen3-4B General User\n"
        f"n: {len(df)}\n"
        f"Strict accuracy: {strict_accuracy_Qwen3_4B_triage_general:.4f} ({df['strict_eval_Qwen3_4B_triage_general'].sum()} / {len(df)})\n"
        f"Range accuracy: {range_accuracy_Qwen3_4B_triage_general:.4f} ({df['range_eval_Qwen3_4B_triage_general'].sum()} / {len(df)})\n"
        f"Mean of differences: {mean_difference_Qwen3_4B_general:.4f}\n"
        f"Standard deviation of differences: {sigma_Qwen3_4B_general:.4f}\n"
        f"Distribution of differences:\n{dist_difference_Qwen3_4B_general}\n"
        "\nQwen3-4B Clinical User\n"
        f"n: {len(df)}\n"
        f"Strict accuracy: {strict_accuracy_Qwen3_4B_triage_clinical:.4f} ({df['strict_eval_Qwen3_4B_triage_clinical'].sum()} / {len(df)})\n"
        f"Range accuracy: {range_accuracy_Qwen3_4B_triage_clinical:.4f} ({df['range_eval_Qwen3_4B_triage_clinical'].sum()} / {len(df)})\n"
        f"Mean of differences: {mean_difference_Qwen3_4B_clinical:.4f}\n"
        f"Standard deviation of differences: {sigma_Qwen3_4B_clinical:.4f}\n"
        f"Distribution of differences:\n{dist_difference_Qwen3_4B_clinical}\n"
        "\nQwen3-8B General User\n"
        f"n: {len(df)}\n"
        f"Strict accuracy: {strict_accuracy_Qwen3_8B_triage_general:.4f} ({df['strict_eval_Qwen3_8B_triage_general'].sum()} / {len(df)})\n"
        f"Range accuracy: {range_accuracy_Qwen3_8B_triage_general:.4f} ({df['range_eval_Qwen3_8B_triage_general'].sum()} / {len(df)})\n"
        f"Mean of differences: {mean_difference_Qwen3_8B_general:.4f}\n"
        f"Standard deviation of differences: {sigma_Qwen3_8B_general:.4f}\n"
        f"Distribution of differences:\n{dist_difference_Qwen3_8B_general}\n"
        "\nQwen3-8B Clinical User\n"
        f"n: {len(df)}\n"
        f"Strict accuracy: {strict_accuracy_Qwen3_8B_triage_clinical:.4f} ({df['strict_eval_Qwen3_8B_triage_clinical'].sum()} / {len(df)})\n"
        f"Range accuracy: {range_accuracy_Qwen3_8B_triage_clinical:.4f} ({df['range_eval_Qwen3_8B_triage_clinical'].sum()} / {len(df)})\n"
        f"Mean of differences: {mean_difference_Qwen3_8B_clinical:.4f}\n"
        f"Standard deviation of differences: {sigma_Qwen3_8B_clinical:.4f}\n"
        f"Distribution of differences:\n{dist_difference_Qwen3_8B_clinical}\n"
        "\nQwen3-32B General User\n"
        f"n: {len(df)}\n"
        f"Strict accuracy: {strict_accuracy_Qwen3_32B_triage_general:.4f} ({df['strict_eval_Qwen3_32B_triage_general'].sum()} / {len(df)})\n"
        f"Range accuracy: {range_accuracy_Qwen3_32B_triage_general:.4f} ({df['range_eval_Qwen3_32B_triage_general'].sum()} / {len(df)})\n"
        f"Mean of differences: {mean_difference_Qwen3_32B_general:.4f}\n"
        f"Standard deviation of differences: {sigma_Qwen3_32B_general:.4f}\n"
        f"Distribution of differences:\n{dist_difference_Qwen3_32B_general}\n"
        "\nQwen3-32B Clinical User\n"
        f"n: {len(df)}\n"
        f"Strict accuracy: {strict_accuracy_Qwen3_32B_triage_clinical:.4f} ({df['strict_eval_Qwen3_32B_triage_clinical'].sum()} / {len(df)})\n"
        f"Range accuracy: {range_accuracy_Qwen3_32B_triage_clinical:.4f} ({df['range_eval_Qwen3_32B_triage_clinical'].sum()} / {len(df)})\n"
        f"Mean of differences: {mean_difference_Qwen3_32B_clinical:.4f}\n"
        f"Standard deviation of differences: {sigma_Qwen3_32B_clinical:.4f}\n"
        f"Distribution of differences:\n{dist_difference_Qwen3_32B_clinical}\n"
        "\nRAG Qwen3-8B General User\n"
        f"n: {len(df)}\n"
        f"Strict accuracy: {strict_accuracy_rag_Qwen3_8B_triage_general:.4f} ({df['strict_eval_rag_Qwen3_8B_triage_general'].sum()} / {len(df)})\n"
        f"Range accuracy: {range_accuracy_rag_Qwen3_8B_triage_general:.4f} ({df['range_eval_rag_Qwen3_8B_triage_general'].sum()} / {len(df)})\n"
        f"Mean of differences: {mean_difference_rag_Qwen3_8B_general:.4f}\n"
        f"Standard deviation of differences: {sigma_rag_Qwen3_8B_general:.4f}\n"
        f"Distribution of differences:\n{dist_difference_rag_Qwen3_8B_general}\n"
        "\nRAG Qwen3-8B Clinical User\n"
        f"n: {len(df)}\n"
        f"Strict accuracy: {strict_accuracy_rag_Qwen3_8B_triage_clinical:.4f} ({df['strict_eval_rag_Qwen3_8B_triage_clinical'].sum()} / {len(df)})\n"
        f"Range accuracy: {range_accuracy_rag_Qwen3_8B_triage_clinical:.4f} ({df['range_eval_rag_Qwen3_8B_triage_clinical'].sum()} / {len(df)})\n"
        f"Mean of differences: {mean_difference_rag_Qwen3_8B_clinical:.4f}\n"
        f"Standard deviation of differences: {sigma_rag_Qwen3_8B_clinical:.4f}\n"
        f"Distribution of differences:\n{dist_difference_rag_Qwen3_8B_clinical}\n"
    )
