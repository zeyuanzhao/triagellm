# POSTPROCESS SPECIALTY PREDICTION

# Import libraries
import pandas as pd
from functions.cleanup import remove_leading_newline, remove_numeration


# Load data from Qwen_spec_ClinicalUser.py and Qwen_spec_GeneralUser.py
df_general = pd.read_csv("MIMIC-IV-Ext-Specialty-General.csv").rename(
    columns={"spec_Qwen3_4B": "spec_Qwen3_4B_General"}
)
df_clinical = pd.read_csv("MIMIC-IV-Ext-Specialty-Clinical.csv").rename(
    columns={"spec_Qwen3_4B": "spec_Qwen3_4B_Clinical"}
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


# Function to extract the prediction from the <specialty> tag
def parse_specialty(specialty):
    # Parse what's in between the <specialty> and </specialty> tags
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


df["specialty_Qwen3_4B_General"] = df["spec_Qwen3_4B_General"].apply(parse_specialty)
df["specialty_Qwen3_4B_Clinical"] = df["spec_Qwen3_4B_Clinical"].apply(parse_specialty)

# Remove leading newlines
df["specialty_Qwen3_4B_General"] = df["specialty_Qwen3_4B_General"].apply(
    remove_leading_newline
)
df["specialty_Qwen3_4B_Clinical"] = df["specialty_Qwen3_4B_Clinical"].apply(
    remove_leading_newline
)

# Remove numerations
df["specialty_Qwen3_4B_General"] = df["specialty_Qwen3_4B_General"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)
df["specialty_Qwen3_4B_Clinical"] = df["specialty_Qwen3_4B_Clinical"].apply(
    lambda x: [remove_numeration(entry) for entry in x]
)

# Clean up dataframe
df = df.drop(
    columns=[
        "spec_Qwen3_4B_General",
        "spec_Qwen3_4B_Clinical",
    ]
)

# Save to CSV
df.to_csv("MIMIC-IV-Ext-Specialty-prediction.csv", index=False) 