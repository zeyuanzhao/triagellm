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
- Ice cream → <specialty>NO ANSWER</specialty>"""
user_prompt = "Diagnosis: {diagnosis}"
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
results = generate_responses(messages, device_map=DEVICE_MAP, batch_size=32)

# Separate thinking from output
thinking_contents, output_contents = separate_thinking(results)
specialty_predictions = []
for output in output_contents:
    specialty_match = re.search(r"<specialty>(.+?)</specialty>", output, re.IGNORECASE)
    specialty_predictions.append(
        specialty_match.group(0).strip()
        if specialty_match
        else "<specialty>NO ANSWER</specialty>"
    )

# Add specialty predictions to the DataFrame
unique_diagnosis["specialty_primary_diagnosis"] = specialty_predictions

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
    return specialty_match.group(1).strip() if specialty_match else "NO ANSWER"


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
            specialty_look_up_dict.get(diagnosis, "Unknown Specialty")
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

# Create Dataset for each modality (Specialty and Diagnosis, Triage)
df_diag_spec = df.copy()
df_triage = df.copy()

# Cleaning the Dataframe for clarity
df_diag_spec = df_diag_spec.drop(
    columns=[
        "subject_id",
        "hadm_id",
        "pain",
        "chiefcomplaint",
        "tests",
        "triage",
        "icd_code",
        "icd_title",
        "icd_version",
    ],
    inplace=False,
)
df_triage = df_triage.drop(
    columns=[
        "subject_id",
        "hadm_id",
        "pain",
        "chiefcomplaint",
        "tests",
        "icd_code",
        "icd_title",
        "icd_version",
        "diagnosis",
        "primary_diagnosis",
        "secondary_diagnosis",
        "specialty_primary_diagnosis",
    ],
    inplace=False,
)

# Save files
df_diag_spec.to_csv("MIMIC-IV-Ext-Diagnosis-Specialty.csv", index=False)
df_triage.to_csv("MIMIC-IV-Ext-Triage.csv", index=False)
