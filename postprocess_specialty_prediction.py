# POSTPROCESS SPECIALTY PREDICTION

# Import libraries
import pandas as pd
from functions.cleanup import remove_leading_newline, remove_numeration
import ast

# Load data from Qwen_specialty_ClinicalUser.py and Qwen_specialty_GeneralUser.py
df = pd.read_csv("MIMIC-IV-Ext-Specialty.csv")


# Function to extract the prediction from the <specialty> tag
def parse_specialty(specialty):
    # Parse what's in between the <specialty> and </specialty> tags
    try:
        specialty_list = ast.literal_eval(specialty)
        if isinstance(specialty_list, list):
            return specialty_list
    except (ValueError, SyntaxError):
        pass
    if specialty == "NO OUTPUT":
        return ["NO OUTPUT"] * 3
    try:
        spec1 = specialty.split("<specialty>")[1].split("</specialty>")[0]
        spec2 = specialty.split("<specialty>")[2].split("</specialty>")[0]
        spec3 = specialty.split("<specialty>")[3].split("</specialty>")[0]
        specialty = [spec1, spec2, spec3]
        return specialty
    except Exception as e:
        print(f"Error parsing specialty: {specialty}", f"{e}")
        return ["PARSING ERROR"] * 3


df["Qwen3_4B_specialty_general"] = df["Qwen3_4B_specialty_general"].apply(
    parse_specialty
)
df["Qwen3_4B_specialty_clinical"] = df["Qwen3_4B_specialty_clinical"].apply(
    parse_specialty
)
df["Qwen3_8B_specialty_general"] = df["Qwen3_8B_specialty_general"].apply(
    parse_specialty
)
df["Qwen3_8B_specialty_clinical"] = df["Qwen3_8B_specialty_clinical"].apply(
    parse_specialty
)
df["rag_Qwen3_8B_specialty_general"] = df["rag_Qwen3_8B_specialty_general"].apply(
    parse_specialty
)
df["rag_Qwen3_8B_specialty_clinical"] = df["rag_Qwen3_8B_specialty_clinical"].apply(
    parse_specialty
)

# Remove leading newlines
df["Qwen3_4B_specialty_general"] = df["Qwen3_4B_specialty_general"].apply(
    remove_leading_newline
)
df["Qwen3_4B_specialty_clinical"] = df["Qwen3_4B_specialty_clinical"].apply(
    remove_leading_newline
)
df["Qwen3_8B_specialty_general"] = df["Qwen3_8B_specialty_general"].apply(
    remove_leading_newline
)
df["Qwen3_8B_specialty_clinical"] = df["Qwen3_8B_specialty_clinical"].apply(
    remove_leading_newline
)
df["rag_Qwen3_8B_specialty_general"] = df["rag_Qwen3_8B_specialty_general"].apply(
    remove_leading_newline
)
df["rag_Qwen3_8B_specialty_clinical"] = df["rag_Qwen3_8B_specialty_clinical"].apply(
    remove_leading_newline
)

# Remove numerations
df["Qwen3_4B_specialty_general"] = df["Qwen3_4B_specialty_general"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["Qwen3_4B_specialty_clinical"] = df["Qwen3_4B_specialty_clinical"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["Qwen3_8B_specialty_general"] = df["Qwen3_8B_specialty_general"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["Qwen3_8B_specialty_clinical"] = df["Qwen3_8B_specialty_clinical"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["rag_Qwen3_8B_specialty_general"] = df["rag_Qwen3_8B_specialty_general"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["rag_Qwen3_8B_specialty_clinical"] = df["rag_Qwen3_8B_specialty_clinical"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)

# Save to CSV
df.to_csv("MIMIC-IV-Ext-Specialty.csv", index=False)
