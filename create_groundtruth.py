# LLM TO CREATE GROUND TRUTH FOR SPRCIALTY AND MERGE IT INTO THE DATASET

# Import libraries
import pandas as pd
from tqdm import tqdm
from functions.LLM import generate_responses, separate_thinking
import re

# Settings
DEVICE_MAP = {"": "cuda:0"}

# Load Data from mimic_iv_preprocessing.py
df = pd.read_csv("MIMIC-IV-Ext-Triage-Specialty-Diagnosis-Decision-Support.csv")

# DEBUG: only run for subset
# df = df.head(10)

# Convert the diagnosis rows into lists - data in columns are stored as strings but actually represent lists
df["primary_diagnosis"] = df["primary_diagnosis"].apply(lambda x: eval(x))

# Flatten all diagnoses
diagnoses = [diagnosis for sublist in df["primary_diagnosis"] for diagnosis in sublist]
unique_diagnosis = set(diagnoses)
unique_diagnosis = pd.DataFrame(unique_diagnosis, columns=["primary_diagnosis"])

# Create system and user prompts
system_prompt = """You are an experienced healthcare professional with expertise in medical specialties.

Task: Determine the most appropriate medical specialty for the given diagnosis.

Instructions:
1. Analyze the diagnosis carefully.
2. Consider which specialty typically manages this condition.
3. If multiple specialties could treat it, choose the primary/most common one.
4. If the diagnosis is ambiguous, infer the most likely specialty based on context.
5. Respond with ONLY the specialty name in <specialty> tags.
6. If all else fails and no specialty is appropriate, respond with <specialty>NO ANSWER</specialty>.

Examples:
- Myocardial infarction → <specialty>Cardiology</specialty>
- Pneumonia → <specialty>Pulmonology</specialty>
- Fracture → <specialty>Orthopedics</specialty>
- PRIMARY DIAGNOSIS: → <specialty>NO ANSWER</specialty>
- Ice cream → <specialty>NO ANSWER</specialty>
- Expiration → <specialty>NO ANSWER</specialty>
"""
user_prompt = """Diagnosis:
{diagnosis}"""
messages = (
    unique_diagnosis["primary_diagnosis"]
    .apply(
        lambda x: [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt.format(diagnosis=x)},
        ]
    )
    .tolist()
)

# Generate specialty ground truths
results = generate_responses(
    messages,
    model="Qwen/Qwen3-8B",
    device_map=DEVICE_MAP,
    batch_size=32,
    max_new_tokens=16384,
)

# Separate thinking from output
thinking_contents, output_contents = separate_thinking(results)


# Add specialty predictions to the DataFrame
unique_diagnosis["specialty_primary_diagnosis"] = output_contents

# Save results to CSV
unique_diagnosis.to_csv("df_specialty_groundtruth.csv", index=False)

# Save thinking and responses to CSV
thinking_df = pd.DataFrame(
    {
        "primary_diagnosis": unique_diagnosis["primary_diagnosis"],
        "response": output_contents,
        "thinking": thinking_contents,
    }
)
thinking_df.to_csv("df_specialty_groundtruth_thinking.csv", index=False)


# Merge ground truth
# Parsing
def parse_response(specialty):
    # Parse whats in between <specialty> and </specialty> tag
    specialty_match = re.search(
        r"<specialty>(.+?)</specialty>", specialty, re.IGNORECASE
    )
    return specialty_match.group(1).strip() if specialty_match else "NO OUTPUT"


unique_diagnosis["specialty_primary_diagnosis"] = unique_diagnosis[
    "specialty_primary_diagnosis"
].apply(parse_response)

# Create a dictionary for fast lookup of specialties
diagnosis_to_specialty = pd.Series(
    unique_diagnosis.specialty_primary_diagnosis.values,
    index=unique_diagnosis.primary_diagnosis,
).to_dict()


# Function to map diagnosis list to a list of specialties
def get_specialties(diagnosis_list_column, specialty_look_up_dict):

    specialty_primary_diagnosis = diagnosis_list_column.apply(
        lambda diagnosis_list: [
            specialty_look_up_dict.get(diagnosis, "UNKNOWN SPECIALTY")
            for diagnosis in diagnosis_list
        ]
    )

    return specialty_primary_diagnosis


# Assign each diagnosis in the list of diagnoses of each row a specialty as a ground truth
df["specialty_primary_diagnosis"] = get_specialties(
    df["primary_diagnosis"], diagnosis_to_specialty
)

# Save files (triage, diag, spec)
df.to_csv("df_mimic_iv_ext_triage_diag_spec.csv", index=False)

df = pd.read_csv("df_mimic_iv_ext_triage_diag_spec.csv")

# Rename columns for clarity
df = df.rename(
    columns={
        "primary_diagnosis": "gt_diagnosis",
        "triage": "gt_triage",
        "specialty_primary_diagnosis": "gt_specialty",
        "secondary_diagnosis": "gt_secondary_diagnosis",
        "diagnosis": "gt_full_diagnosis",
    }
)

# Create separate CSV files for diagnosis, triage, and specialty
df_diag = df[
    [
        "stay_id",
        "patient_info",
        "initial_vitals",
        "HPI",
        "gt_full_diagnosis",
        "gt_secondary_diagnosis",
        "gt_diagnosis",
    ]
].sort_values(by=["stay_id"])
df_triage = df[
    ["stay_id", "patient_info", "initial_vitals", "HPI", "gt_triage"]
].sort_values(by=["stay_id"])
df_spec = df[
    ["stay_id", "patient_info", "initial_vitals", "HPI", "gt_specialty"]
].sort_values(by=["stay_id"])

# Save files
df_diag.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)
df_triage.to_csv("MIMIC-IV-Ext-Triage.csv", index=False)
df_spec.to_csv("MIMIC-IV-Ext-Specialty.csv", index=False)
