## PREDICT SPECIATLY AND DIAGNOSIS GENERAL USER CASE

# Import libraries
import pandas as pd
from functions.LLM import generate_responses, separate_thinking

# Settings
DEVICE_MAP = {"": "cuda:1"}

# Load data from create_ground_truth_specialty.py
df = pd.read_csv("MIMIC-IV-Ext-Diagnosis-Specialty.csv")

# DEBUG: Run on subset
df = df.head(100)

# Create system and user prompts
system_prompt = """You are an experienced healthcare professional with expertise in determining the most appropriate diagnoses based on a patient's history of present illness and personal information.

Task: Determine the 3 most appropriate medical specialties. Determine the 3 most appropriate diagnoses.

Instructions:
1. Analyze the patient's history of present illness and personal information carefully.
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
user_prompt = (
    "History of present illness: {hpi} and personal information: {patient_info}."
)
messages = df.apply(
    lambda x: [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_prompt.format(hpi=x["HPI"], patient_info=x["patient_info"]),
        },
    ],
    axis=1,
).to_list()

results = generate_responses(messages, device_map=DEVICE_MAP)
thinking_contents, output_contents = separate_thinking(results)

df["diag_Qwen3_4B"] = output_contents
df.to_csv("MIMIC-IV-Ext-Diagnosis-General.csv", index=False)