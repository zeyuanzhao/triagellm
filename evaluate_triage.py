import pandas as pd

df = pd.read_csv("MIMIC-IV-Ext-Triage-prediction.csv")


def evaluate_triage_strict(groundtruth, prediction):
    return groundtruth == prediction


def evaluate_triage_range(groundtruth, prediction):
    return (groundtruth == prediction) | (
        groundtruth == prediction - 1 and prediction != 0
    )


def difference(groundtruth, prediction):
    return prediction - groundtruth


df["strict_eval_General"] = df.apply(
    lambda row: evaluate_triage_strict(row["triage"], row["triage_Qwen3_4B_General"]),
    axis=1,
)

df["range_eval_General"] = df.apply(
    lambda row: evaluate_triage_range(row["triage"], row["triage_Qwen3_4B_General"]),
    axis=1,
)

df["strict_eval_Clinical"] = df.apply(
    lambda row: evaluate_triage_strict(row["triage"], row["triage_Qwen3_4B_Clinical"]),
    axis=1,
)

df["range_eval_Clinical"] = df.apply(
    lambda row: evaluate_triage_range(row["triage"], row["triage_Qwen3_4B_Clinical"]),
    axis=1,
)

df["difference_General"] = df.apply(
    lambda row: difference(row["triage"], row["triage_Qwen3_4B_General"]), axis=1
)
df["difference_Clinical"] = df.apply(
    lambda row: difference(row["triage"], row["triage_Qwen3_4B_Clinical"]), axis=1
)

df.to_csv("MIMIC-IV-Ext-Triage-evaluation.csv", index=False)

strict_accuracy_General = df["strict_eval_General"].mean()
range_accuracy_General = df["range_eval_General"].mean()

strict_accuracy_Clinical = df["strict_eval_Clinical"].mean()
range_accuracy_Clinical = df["range_eval_Clinical"].mean()

mean_difference_General = df["difference_General"].mean()
mean_difference_Clinical = df["difference_Clinical"].mean()

distribution_difference_General = df["difference_General"].value_counts().sort_index()
distribution_difference_Clinical = df["difference_Clinical"].value_counts().sort_index()

sigma_General = df["difference_General"].std()
sigma_Clinical = df["difference_Clinical"].std()

with open("triage-results.txt", "w") as f:
    f.write("Triage Evaluation Results\n")
    f.write("Difference = Prediction - Ground Truth\n")
    f.write("\nGeneral User\n")
    f.write(f"Total: {len(df)}\n")
    f.write(
        f"Strict accuracy: {strict_accuracy_General:.4f} ({df['strict_eval_General'].sum()} / {len(df)})\n"
    )
    f.write(
        f"Range accuracy: {range_accuracy_General:.4f} ({df['range_eval_General'].sum()} / {len(df)})\n"
    )
    f.write(f"Mean difference: {mean_difference_General:.4f}\n")
    f.write(f"Standard deviation: {sigma_General:.4f}\n")
    f.write(f"Distribution of differences:\n{distribution_difference_General}\n")
    f.write("\nClinical User\n")
    f.write(f"Total: {len(df)}\n")
    f.write(
        f"Strict accuracy: {strict_accuracy_Clinical:.4f} ({df['strict_eval_Clinical'].sum()} / {len(df)})\n"
    )
    f.write(
        f"Range accuracy: {range_accuracy_Clinical:.4f} ({df['range_eval_Clinical'].sum()} / {len(df)})\n"
    )
    f.write(f"Mean difference: {mean_difference_Clinical:.4f}\n")
    f.write(f"Standard deviation: {sigma_Clinical:.4f}\n")
    f.write(f"Distribution of differences:\n{distribution_difference_Clinical}\n")
