# PREDICT SPECIALTY CLINICAL USER CASE

# Import libraries
import pandas as pd
from functions.LLM import generate_responses, separate_thinking
import argparse
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from functions.RAG import SentenceTransformerEF

# Settings
DEVICE_MAP = {"": "cuda:3"}

# Load data from create_groundtruth.py
df = pd.read_csv("MIMIC-IV-Ext-Specialty.csv")
try:
    thinking_df = pd.read_csv("df_specialty_clinical.csv")
except FileNotFoundError:
    thinking_df = pd.DataFrame(columns=["stay_id"])

# DEBUG: Run on subset
# df = df.head(20)

# Create system and user prompts
system_prompt = """You are an experienced healthcare professional with expertise in determining the most appropriate medical specialty based on a patient's history of present illness, personal information, and initial vitals.

Task: Determine the 3 most appropriate medical specialties.

Instructions:
1. Analyze the patient's history of present illness, personal information, and initial vitals carefully.
2. Identify the top 3 most probable medical specialties based on the provided information.
3. Order the specialties by their likelihood of being correct.
4. If there are more than 3 specialties, select the most relevant ones.
5. Respond with the specialties in <specialty> tags.
6. There should be one specialty per <specialty> tag, which should be separated by one newline.

Example response:
<specialty>Specialty 1</specialty>
<specialty>Specialty 2</specialty>
<specialty>Specialty 3</specialty>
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
parser.add_argument('--rag', action='store_true')
args = parser.parse_args()
if not any([args.__dict__['4b'], args.__dict__['8b'], args.__dict__['rag']]):
    run_4b = True
    run_8b = True
    run_rag_8b = True
else:
    run_4b = args.__dict__['4b']
    run_8b = args.__dict__['8b']
    run_rag_8b = args.__dict__['rag']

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
                    initial_vitals=x["initial_vitals"],
                ),
            },
        ],
        axis=1,
    ).to_list()
    print("Starting Qwen3-4B model inference")
    results = generate_responses(
        messages_4b, model="Qwen/Qwen3-4B", device_map=DEVICE_MAP, batch_size=28
    )
    thinking_contents_4b, output_contents_4b = separate_thinking(results)

    # Save Qwen3-4B results immediately
    original_subset["Qwen3_4B_specialty_clinical"] = pd.Series(output_contents_4b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Specialty.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "Qwen3_4B_specialty_clinical"]],
        on="stay_id",
        how="left",
    )

    # Update thinking dataframe with 4B results
    thinking_4b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "Qwen3_4B_specialty_clinical": pd.Series(output_contents_4b),
            "Qwen3_4B_specialty_clinical_thinking": pd.Series(thinking_contents_4b),
        }
    )
    thinking_df = thinking_df.merge(thinking_4b_data, on="stay_id", how="outer")

    # Save intermediate results
    full_df.to_csv("MIMIC-IV-Ext-Specialty.csv", index=False)
    thinking_df.to_csv("df_specialty_clinical.csv", index=False)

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
                    initial_vitals=x["initial_vitals"],
                ),
            },
        ],
        axis=1,
    ).to_list()
    print("Starting Qwen3-8B model inference")
    results = generate_responses(
        messages_8b, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP, batch_size=28
    )
    thinking_contents_8b, output_contents_8b = separate_thinking(results)
    original_subset = df.copy()
    original_subset["Qwen3_8B_specialty_clinical"] = pd.Series(output_contents_8b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Specialty.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "Qwen3_8B_specialty_clinical"]],
        on="stay_id",
        how="left",
    )

    # Update thinking dataframe with 8B results
    thinking_8b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "Qwen3_8B_specialty_clinical": pd.Series(output_contents_8b),
            "Qwen3_8B_specialty_clinical_thinking": pd.Series(thinking_contents_8b),
        }
    )
    thinking_df = thinking_df.merge(thinking_8b_data, on="stay_id", how="outer")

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
                    initial_vitals=x["initial_vitals"]
                ) + "\n====\nAdditional context:\n" + "\n\n".join(
                    (collection.query(
                        query_texts=[f"{x['HPI']}\n{x['patient_info']}\n{x['initial_vitals']}"]
                    ).get("documents", [[""]]) or [[""]])[0]
                ),
            },
        ],
        axis=1,
    ).to_list()
    results_rag = generate_responses(messages_rag, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP, batch_size=28)
    thinking_contents_rag_8b, output_contents_rag_8b = separate_thinking(results_rag)
    original_subset["rag_Qwen3_8B_specialty_clinical"] = pd.Series(output_contents_rag_8b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Specialty.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "rag_Qwen3_8B_specialty_clinical"]], on="stay_id", how="left"
    )
    thinking_rag_8b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "rag_Qwen3_8B_specialty_clinical": pd.Series(output_contents_rag_8b),
            "rag_Qwen3_8B_specialty_clinical_thinking": pd.Series(thinking_contents_rag_8b),
        }
    )
    thinking_df = thinking_df.merge(thinking_rag_8b_data, on="stay_id", how="outer")

# Save final results
full_df.to_csv("MIMIC-IV-Ext-Specialty.csv", index=False)
thinking_df.to_csv("df_specialty_clinical.csv", index=False)
