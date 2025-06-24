# POSTPROCESS DIAGNOSIS PREDICTION

# Import libraries
import pandas as pd
import re

# Load data from Qwen_diag_ClinicalUser.py and Qwen_diag_GeneralUser.py
df_general = pd.read_csv("MIMIC-IV-Ext-Diagnosis-General.csv")
df_clinical = pd.read_csv("MIMIC-IV-Ext-Diagnosis-Clinical.csv")
df = pd.concat([df_general, df_clinical], ignore_index=True)

## Function to extract the prediction from the <diagnosis> tag
def parse_diagnosis(diagnosis):
    # Parse 'whats in between the <diagnosis> and </diagnosis> tags
    if diagnosis == "NO OUTPUT":
        return ["NO OUTPUT"] * 3
    diag1 = diagnosis.split('<diagnosis>')[1].split('</diagnosis>')[0]
    diag2 = diagnosis.split('<diagnosis>')[2].split('</diagnosis>')[0]
    diag3 = diagnosis.split('<diagnosis>')[3].split('</diagnosis>')[0]
    diagnosis = [diag1, diag2, diag3]
    return diagnosis

df["diagnosis_Qwen3_4B_General"] = df_general["diag_Qwen3_4B"].apply(parse_diagnosis)
df["diagnosis_Qwen3_4B_Clinical"] = df_clinical["diag_Qwen3_4B"].apply(parse_diagnosis)

