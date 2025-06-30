# PREDICT DIAGNOSIS CLINICAL USER CASE

# Import libraries
import pandas as pd
from functions.LLM import generate_responses, separate_thinking

# Settings
DEVICE_MAP = {"": "cuda:1"}

# Load data from create_groundtruth.py
df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
try:
    thinking_df = pd.read_csv("df_diagnosis_clinical.csv")
except FileNotFoundError:
    thinking_df = pd.DataFrame(columns=["stay_id"])

# DEBUG: Run on subset
# df = df.head(20)

# Create system and user prompts
system_prompt = """You are an experienced healthcare professional with expertise in determining the most appropriate diagnoses based on a patient's history of present illness, personal information, and initial vitals.

Task: Determine the 3 most appropriate diagnoses.

Instructions:
1. Analyze the patient's history of present illness, personal information, and initial vitals carefully.
2. Identify the top 3 most probable diagnoses based on the provided information.
3. Order the diagnoses by their likelihood of being correct.
4. If there are more than 3 diagnoses, select the most relevant ones.
5. Respond with the diagnoses in <diagnosis> tags.
6. There should be one diagnosis per <diagnosis> tag, which should be separated by one newline.

Example response:
<diagnosis>Diagnosis 1</diagnosis>
<diagnosis>Diagnosis 2</diagnosis>
<diagnosis>Diagnosis 3</diagnosis>
"""
user_prompt = """History of present illness: 
{hpi}
====
Personal information: 
{patient_info}.
====
Initial vitals:
{initial_vitals}."""
messages = df.apply(
    lambda x: [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_prompt.format(
                hpi=x["HPI"],
                patient_info=x["patient_info"],
                initial_vitals=x["initial_vitals"],
            ),
        },
    ],
    axis=1,
).to_list()

# Store original subset for consistent row alignment
original_subset = df.copy()

# Generate responses and separate thinking from output for Qwen3-4B
print("Starting Qwen3-4B model inference")
results = generate_responses(messages, model="Qwen/Qwen3-4B", device_map=DEVICE_MAP)
thinking_contents_4b, output_contents_4b = separate_thinking(results)

# Save Qwen3-4B results immediately
original_subset["Qwen3_4B_diagnosis_clinical"] = pd.Series(output_contents_4b)
full_df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
full_df = full_df.merge(
    original_subset[["stay_id", "Qwen3_4B_diagnosis_clinical"]],
    on="stay_id",
    how="left",
)

# Update thinking dataframe with 4B results
thinking_4b_data = pd.DataFrame(
    {
        "stay_id": original_subset["stay_id"],
        "Qwen3_4B_diagnosis_clinical": pd.Series(output_contents_4b),
        "Qwen3_4B_diagnosis_clinical_thinking": pd.Series(thinking_contents_4b),
    }
)
thinking_df = thinking_df.merge(thinking_4b_data, on="stay_id", how="outer")

# Save intermediate results
full_df.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)
thinking_df.to_csv("df_diagnosis_clinical.csv", index=False)

# Generate responses and separate thinking from output for Qwen3-8B
print("Starting Qwen3-8B model inference...")
results = generate_responses(messages, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP)
thinking_contents_8b, output_contents_8b = separate_thinking(results)

# Save Qwen3-8B results
original_subset["Qwen3_8B_diagnosis_clinical"] = pd.Series(output_contents_8b)
full_df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
full_df = full_df.merge(
    original_subset[["stay_id", "Qwen3_8B_diagnosis_clinical"]],
    on="stay_id",
    how="left",
)

# Update thinking dataframe with 8B results
thinking_8b_data = pd.DataFrame(
    {
        "stay_id": original_subset["stay_id"],
        "Qwen3_8B_diagnosis_clinical": pd.Series(output_contents_8b),
        "Qwen3_8B_diagnosis_clinical_thinking": pd.Series(thinking_contents_8b),
    }
)
thinking_df = thinking_df.merge(thinking_8b_data, on="stay_id", how="outer")

# Save final results
full_df.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)
thinking_df.to_csv("df_diagnosis_clinical.csv", index=False)
