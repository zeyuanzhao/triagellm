# PREDICT TRIAGE/ACUITY CLINICAL USER CASE

# Import libraries
import pandas as pd
from functions.LLM import generate_responses, separate_thinking
import argparse
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from functions.RAG import SentenceTransformerEF

# Settings
DEVICE_MAP = "auto"

# Load Data from create_groundtruth.py
df = pd.read_csv("MIMIC-IV-Ext-Triage.csv")
try:
    thinking_df = pd.read_csv("df_triage_clinical.csv")
except FileNotFoundError:
    thinking_df = pd.DataFrame(columns=["stay_id"])

# DEBUG: Run on subset
# df = df.head(20)

# Create system and user prompts
system_prompt = """You are a nurse with emergency and triage experience. You have expertise in determining the most appropriate triage level using the patient's history of present illness, personal information and initial vitals. 
You will assign a triage level based on the Emergency Severity Index (ESI), which ranges from ESI level 1 (highest acuity) to ESI level 5 (lowest acuity):
1: Assign if the patient requires immediate lifesaving intervention.
2: Assign if the patient is in a high-risk situation (e.g., confused, lethargic, disoriented, or experiencing severe pain/distress).
3: Assign if the patient requires two or more diagnostic or therapeutic interventions and their vital signs are within acceptable limits for non-urgent care.
4: Assign if the patient requires one diagnostic or therapeutic intervention (e.g., lab test, imaging, or EKG).
5: Assign if the patient does not require any diagnostic or therapeutic interventions beyond a physical exam (e.g., no labs, imaging, or wound care).

Task: Determine the triage level

Instructions:
1. Analyze the patient's history of present illness, personal information, and initial vitals carefully.
2. Identify the most appropriate triage level based on the provided information.
3. Respond with the triage level in an <acuity> tag.
4. Respond only with a number from 1 to 5 inside the tag, corresponding to the ESI levels.
5. There should be only one <acuity> tag in the response.

Example response:
<acuity>[integer 1-5]</acuity>
"""
user_prompt = """History of present illness: 
{hpi}
====
Personal information: 
{patient_info}.
====
Initial vitals:
{initial_vitals}."""
# Store original subset for consistent row alignment
original_subset = df.copy()

# Argument parsing for model selection
parser = argparse.ArgumentParser()
parser.add_argument('--4b', action='store_true')
parser.add_argument('--8b', action='store_true')
parser.add_argument('--32b', action='store_true')
parser.add_argument('--rag', action='store_true')
args = parser.parse_args()
if not any([args.__dict__['4b'], args.__dict__['8b'], args.__dict__['rag'], args.__dict__['32b']]):
    run_4b = True
    run_8b = True
    run_rag_8b = True
    run_32b = True
else:
    run_4b = args.__dict__['4b']
    run_8b = args.__dict__['8b']
    run_rag_8b = args.__dict__['rag']
    run_32b = args.__dict__['32b']

# Generate responses and separate thinking from output for Qwen3-4B
if run_4b:
    messages_4b = df.apply(
        lambda x: [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt.format(
                    hpi=x["HPI"],
                    patient_info=x["patient_info"],
                    initial_vitals=x.get("initial_vitals", ""),
                ),
            },
        ],
        axis=1,
    ).to_list()
    print("Starting Qwen3-4B model inference")
    results = generate_responses(messages_4b, model="Qwen/Qwen3-4B", device_map=DEVICE_MAP)
    thinking_contents_4b, output_contents_4b = separate_thinking(results)

    # Save Qwen3-4B results immediately
    original_subset["Qwen3_4B_triage_clinical"] = pd.Series(output_contents_4b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Triage.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "Qwen3_4B_triage_clinical"]], on="stay_id", how="left"
    )

    # Update thinking dataframe with 4B results
    thinking_4b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "Qwen3_4B_triage_clinical": pd.Series(output_contents_4b),
            "Qwen3_4B_triage_clinical_thinking": pd.Series(thinking_contents_4b),
        }
    )
    thinking_df = thinking_df.merge(thinking_4b_data, on="stay_id", how="outer")

    # Save intermediate results
    full_df.to_csv("MIMIC-IV-Ext-Triage.csv", index=False)
    thinking_df.to_csv("df_triage_clinical.csv", index=False)

# Generate responses and separate thinking from output for Qwen3-8B
if run_8b:
    messages_8b = df.apply(
        lambda x: [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt.format(
                    hpi=x["HPI"],
                    patient_info=x["patient_info"],
                    initial_vitals=x.get("initial_vitals", ""),
                ),
            },
        ],
        axis=1,
    ).to_list()
    print("Starting Qwen3-8B model inference")
    results = generate_responses(messages_8b, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP)
    thinking_contents_8b, output_contents_8b = separate_thinking(results)
    original_subset = df.copy()
    original_subset["Qwen3_8B_triage_clinical"] = pd.Series(output_contents_8b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Triage.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "Qwen3_8B_triage_clinical"]], on="stay_id", how="left"
    )
    thinking_8b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "Qwen3_8B_triage_clinical": pd.Series(output_contents_8b),
            "Qwen3_8B_triage_clinical_thinking": pd.Series(thinking_contents_8b),
        }
    )
    thinking_df = thinking_df.merge(thinking_8b_data, on="stay_id", how="outer")

# Generate responses and separate thinking from output for Qwen3-32B
if run_32b:
    messages_32b = df.apply(
        lambda x: [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt.format(
                    hpi=x["HPI"],
                    patient_info=x["patient_info"],
                    initial_vitals=x.get("initial_vitals", ""),
                ),
            },
        ],
        axis=1,
    ).to_list()
    print("Starting Qwen3-32B model inference")
    results = generate_responses(messages_32b, model="Qwen/Qwen3-32B", device_map=DEVICE_MAP)
    thinking_contents_32b, output_contents_32b = separate_thinking(results)
    original_subset = df.copy()
    original_subset["Qwen3_32B_triage_clinical"] = pd.Series(output_contents_32b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Triage.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "Qwen3_32B_triage_clinical"]], on="stay_id", how="left"
    )
    thinking_32b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "Qwen3_32B_triage_clinical": pd.Series(output_contents_32b),
            "Qwen3_32B_triage_clinical_thinking": pd.Series(thinking_contents_32b),
        }
    )
    thinking_df = thinking_df.merge(thinking_32b_data, on="stay_id", how="outer")

# Generate responses and separate thinking from output for rag_8b
if run_rag_8b:
    print("Starting RAG Qwen3-8B model inference")
    client = chromadb.PersistentClient(path="rag_data/chroma_db")
    ef = SentenceTransformerEF()
    collection = client.get_or_create_collection(
        name="rag", embedding_function=ef  # type: ignore[arg-type]
    )
    messages_rag = df.apply(
        lambda x: [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt.format(
                    hpi=x["HPI"],
                    patient_info=x["patient_info"],
                    initial_vitals=x.get("initial_vitals", "")
                ) + "\n====\nAdditional context:\n" + "\n\n".join(
                    (collection.query(
                        query_texts=[f"{x['HPI']}\n{x['patient_info']}\n{x.get('initial_vitals', '')}"]
                    ).get("documents", [[""]]) or [[""]])[0]
                ),
            },
        ],
        axis=1,
    ).to_list()
    results_rag = generate_responses(messages_rag, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP)
    thinking_contents_rag_8b, output_contents_rag_8b = separate_thinking(results_rag)
    original_subset["rag_Qwen3_8B_triage_clinical"] = pd.Series(output_contents_rag_8b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Triage.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "rag_Qwen3_8B_triage_clinical"]], on="stay_id", how="left"
    )
    thinking_rag_8b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "rag_Qwen3_8B_triage_clinical": pd.Series(output_contents_rag_8b),
            "rag_Qwen3_8B_triage_clinical_thinking": pd.Series(thinking_contents_rag_8b),
        }
    )
    thinking_df = thinking_df.merge(thinking_rag_8b_data, on="stay_id", how="outer")

# Save final results
full_df.to_csv("MIMIC-IV-Ext-Triage.csv", index=False)
thinking_df.to_csv("df_triage_clinical.csv", index=False)
