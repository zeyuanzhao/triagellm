# POSTPROCESS Triage PREDICTION

# Import libraries
import pandas as pd
import re
import ast

# Load data from Qwen_triage_ClinicalUser.py and Qwen_triage_GeneralUser.py
df = pd.read_csv("MIMIC-IV-Ext-Triage.csv")


# Function to extract the prediction from the <acuity> tag
def parse_triage(triage):
    # Parse what's in between the <acuity> and </acuity> tags
    if isinstance(triage, int):
        return str(triage)
    if triage == "NO OUTPUT":
        return "NO OUTPUT"
    try:
        triage = triage.split("<acuity>")[-1].split("</acuity>")[0]
        return triage
    except Exception as e:
        print(f"Error parsing triage: {triage}", f"{e}")
        return "PARSING ERROR"


df["Qwen3_4B_triage_general"] = df["Qwen3_4B_triage_general"].apply(parse_triage)
df["Qwen3_4B_triage_clinical"] = df["Qwen3_4B_triage_clinical"].apply(parse_triage)
df["Qwen3_8B_triage_general"] = df["Qwen3_8B_triage_general"].apply(parse_triage)
df["Qwen3_8B_triage_clinical"] = df["Qwen3_8B_triage_clinical"].apply(parse_triage)
df["Qwen3_32B_triage_general"] = df["Qwen3_32B_triage_general"].apply(parse_triage)
df["Qwen3_32B_triage_clinical"] = df["Qwen3_32B_triage_clinical"].apply(parse_triage)
df["rag_Qwen3_8B_triage_general"] = df["rag_Qwen3_8B_triage_general"].apply(parse_triage)
df["rag_Qwen3_8B_triage_clinical"] = df["rag_Qwen3_8B_triage_clinical"].apply(parse_triage)

# Function to remove "esi level" string before the triage prediction
def extract_esi_level(text):
    # Regular expression to find "ESI Level" followed by a number
    if pd.isna(text):
        return text
    else:
        match = re.search(r"esi level\s*(\d+)", text.lower())

        if match:
            return match.group(1)  # Extract the number part
        else:
            return text


df["Qwen3_4B_triage_general"] = df["Qwen3_4B_triage_general"].apply(extract_esi_level)
df["Qwen3_4B_triage_clinical"] = df["Qwen3_4B_triage_clinical"].apply(extract_esi_level)
df["Qwen3_8B_triage_general"] = df["Qwen3_8B_triage_general"].apply(extract_esi_level)
df["Qwen3_8B_triage_clinical"] = df["Qwen3_8B_triage_clinical"].apply(extract_esi_level)
df["Qwen3_32B_triage_general"] = df["Qwen3_32B_triage_general"].apply(extract_esi_level)
df["Qwen3_32B_triage_clinical"] = df["Qwen3_32B_triage_clinical"].apply(extract_esi_level)
df["rag_Qwen3_8B_triage_general"] = df["rag_Qwen3_8B_triage_general"].apply(extract_esi_level)
df["rag_Qwen3_8B_triage_clinical"] = df["rag_Qwen3_8B_triage_clinical"].apply(extract_esi_level)

# Convert the prediction to int
def convert_to_int(text):
    try:
        return int(text)  # Try to convert the string to an integer
    except ValueError as e:
        print(f"Value error: {text}", f"{e}")
        return text


df["Qwen3_4B_triage_general"] = df["Qwen3_4B_triage_general"].apply(convert_to_int)
df["Qwen3_4B_triage_clinical"] = df["Qwen3_4B_triage_clinical"].apply(convert_to_int)
df["Qwen3_8B_triage_general"] = df["Qwen3_8B_triage_general"].apply(convert_to_int)
df["Qwen3_8B_triage_clinical"] = df["Qwen3_8B_triage_clinical"].apply(convert_to_int)
df["Qwen3_32B_triage_general"] = df["Qwen3_32B_triage_general"].apply(convert_to_int)
df["Qwen3_32B_triage_clinical"] = df["Qwen3_32B_triage_clinical"].apply(convert_to_int)
df["rag_Qwen3_8B_triage_general"] = df["rag_Qwen3_8B_triage_general"].apply(convert_to_int)
df["rag_Qwen3_8B_triage_clinical"] = df["rag_Qwen3_8B_triage_clinical"].apply(convert_to_int)

# Save to CSV
df.to_csv("MIMIC-IV-Ext-Triage.csv", index=False)
