# POSTPROCESS DIAGNOSIS PREDICTION

# Import libraries
import pandas as pd
from functions.cleanup import remove_leading_newline, remove_numeration


# Load data from Qwen_diag_ClinicalUser.py and Qwen_diag_GeneralUser.py
df_general = pd.read_csv("MIMIC-IV-Ext-Diagnosis-General.csv").rename(
    columns={"diag_Qwen3_4B": "diag_Qwen3_4B_General"}
)
df_clinical = pd.read_csv("MIMIC-IV-Ext-Diagnosis-Clinical.csv").rename(
    columns={"diag_Qwen3_4B": "diag_Qwen3_4B_Clinical"}
)
df = df_general.merge(
    df_clinical.drop(
        columns=[
            col
            for col in df_clinical.columns
            if col in df_general.columns and col != "stay_id"
        ]
    ),
    on="stay_id",
    how="outer",
)
del df_general, df_clinical


# Function to extract the prediction from the <diagnosis> tag
def parse_diagnosis(diagnosis):
    # Parse what's in between the <diagnosis> and </diagnosis> tags
    if diagnosis == "NO OUTPUT":
        return ["NO OUTPUT"] * 3
    try:
        diag1 = diagnosis.split("<diagnosis>")[1].split("</diagnosis>")[0]
        diag2 = diagnosis.split("<diagnosis>")[2].split("</diagnosis>")[0]
        diag3 = diagnosis.split("<diagnosis>")[3].split("</diagnosis>")[0]
        diagnosis = [diag1, diag2, diag3]
        return diagnosis
    except Exception as e:
        print(f"Error parsing diagnosis: {diagnosis}", f"{e}")
        return ["PARSING ERROR"] * 3


df["diagnosis_Qwen3_4B_General"] = df["diag_Qwen3_4B_General"].apply(parse_diagnosis)
df["diagnosis_Qwen3_4B_Clinical"] = df["diag_Qwen3_4B_Clinical"].apply(parse_diagnosis)

# Remove leading newlines
df["diagnosis_Qwen3_4B_General"] = df["diagnosis_Qwen3_4B_General"].apply(
    remove_leading_newline
)
df["diagnosis_Qwen3_4B_Clinical"] = df["diagnosis_Qwen3_4B_Clinical"].apply(
    remove_leading_newline
)

# Remove numerations
df["diagnosis_Qwen3_4B_General"] = df["diagnosis_Qwen3_4B_General"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["diagnosis_Qwen3_4B_Clinical"] = df["diagnosis_Qwen3_4B_Clinical"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)

# Clean up dataframe
df = df.drop(
    columns=[
        "diag_Qwen3_4B_General",
        "diag_Qwen3_4B_Clinical",
    ]
)

# Save to CSV
df.to_csv("MIMIC-IV-Ext-Diagnosis-prediction.csv", index=False)
