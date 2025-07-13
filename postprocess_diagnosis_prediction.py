# POSTPROCESS DIAGNOSIS PREDICTION

# Import libraries
import pandas as pd
import ast
from functions.cleanup import remove_leading_newline, remove_numeration


# Load data from Qwen_diagnosis_ClinicalUser.py and Qwen_diagnosis_GeneralUser.py
df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")


# Function to extract the prediction from the <diagnosis> tag
def parse_diagnosis(diagnosis):
    # Parse what's in between the <diagnosis> and </diagnosis> tags
    try:
        diagnosis_list = ast.literal_eval(diagnosis)
        if isinstance(diagnosis_list, list):
            return diagnosis_list
    except (ValueError, SyntaxError):
        pass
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


df["Qwen3_4B_diagnosis_general"] = df["Qwen3_4B_diagnosis_general"].apply(
    parse_diagnosis
)
df["Qwen3_4B_diagnosis_clinical"] = df["Qwen3_4B_diagnosis_clinical"].apply(
    parse_diagnosis
)
df["Qwen3_8B_diagnosis_general"] = df["Qwen3_8B_diagnosis_general"].apply(
    parse_diagnosis
)
df["Qwen3_8B_diagnosis_clinical"] = df["Qwen3_8B_diagnosis_clinical"].apply(
    parse_diagnosis
)
df["rag_Qwen3_8B_diagnosis_general"] = df["rag_Qwen3_8B_diagnosis_general"].apply(
    parse_diagnosis
)
df["rag_Qwen3_8B_diagnosis_clinical"] = df["rag_Qwen3_8B_diagnosis_clinical"].apply(
    parse_diagnosis
)

# Remove leading newlines
df["Qwen3_4B_diagnosis_general"] = df["Qwen3_4B_diagnosis_general"].apply(
    remove_leading_newline
)
df["Qwen3_4B_diagnosis_clinical"] = df["Qwen3_4B_diagnosis_clinical"].apply(
    remove_leading_newline
)
df["Qwen3_8B_diagnosis_general"] = df["Qwen3_8B_diagnosis_general"].apply(
    remove_leading_newline
)
df["Qwen3_8B_diagnosis_clinical"] = df["Qwen3_8B_diagnosis_clinical"].apply(
    remove_leading_newline
)
df["rag_Qwen3_8B_diagnosis_general"] = df["rag_Qwen3_8B_diagnosis_general"].apply(
    remove_leading_newline
)
df["rag_Qwen3_8B_diagnosis_clinical"] = df["rag_Qwen3_8B_diagnosis_clinical"].apply(
    remove_leading_newline
)

# Remove numerations
df["Qwen3_4B_diagnosis_general"] = df["Qwen3_4B_diagnosis_general"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["Qwen3_4B_diagnosis_clinical"] = df["Qwen3_4B_diagnosis_clinical"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["Qwen3_8B_diagnosis_general"] = df["Qwen3_8B_diagnosis_general"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["Qwen3_8B_diagnosis_clinical"] = df["Qwen3_8B_diagnosis_clinical"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["rag_Qwen3_8B_diagnosis_general"] = df["rag_Qwen3_8B_diagnosis_general"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["rag_Qwen3_8B_diagnosis_clinical"] = df["rag_Qwen3_8B_diagnosis_clinical"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)

# Save to CSV
df.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)
