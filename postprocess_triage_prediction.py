# POSTPROCESS Triage PREDICTION

# Import libraries
import pandas as pd
import re
import ast
from functions.cleanup import remove_leading_newline

# Load data from Qwen_triage_ClinicalUser.py and Qwen_triage_GeneralUser.py
df_general = pd.read_csv("MIMIC-IV-Ext-Triage-General.csv").rename(
    columns={"triage_Qwen3_4B": "triage_Qwen3_4B_General"}
)
df_clinical = pd.read_csv("MIMIC-IV-Ext-Triage-Clinical.csv").rename(
    columns={"triage_Qwen3_4B": "triage_Qwen3_4B_Clinical"}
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


# Function to extract the prediction from the <acuity> tag
def parse_triage(triage):
    # Parse what's in between the <acuity> and </acuity> tags
    try:
        triage_int = ast.literal_eval(triage)
        if isinstance(triage_int, int):
            return triage_int
    except (ValueError, SyntaxError):
        pass
    if triage == "NO OUTPUT":
        return "NO OUTPUT"
    try:
        triage = triage.split("<acuity>")[-1].split("</acuity>")[0]
        return triage
    except Exception as e:
        print(f"Error parsing triage: {triage}", f"{e}")
        return "PARSING ERROR"


df["triage_Qwen3_4B_General"] = df["triage_Qwen3_4B_General"].apply(parse_triage)
df["triage_Qwen3_4B_Clinical"] = df["triage_Qwen3_4B_Clinical"].apply(parse_triage)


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


df["triage_Qwen3_4B_General"] = df["triage_Qwen3_4B_General"].apply(extract_esi_level)
df["triage_Qwen3_4B_Clinical"] = df["triage_Qwen3_4B_Clinical"].apply(extract_esi_level)


# Convert the prediction to int
def convert_to_int(text):
    try:
        return int(text)  # Try to convert the string to an integer
    except ValueError as e:
        print(f"Value error: {text}", f"{e}")
        return text


df["triage_Qwen3_4B_General"] = df["triage_Qwen3_4B_General"].apply(convert_to_int)
df["triage_Qwen3_4B_Clinical"] = df["triage_Qwen3_4B_Clinical"].apply(convert_to_int)

# Save to CSV
df.to_csv("MIMIC-IV-Ext-Triage-prediction.csv", index=False)
