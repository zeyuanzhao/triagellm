# PREDICT DIAGNOSIS CLINICAL USER CASE

# Import libraries
import pandas as pd
from functions.LLM import generate_responses, separate_thinking
import argparse
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from functions.RAG import SentenceTransformerEF
from MedRAG.src.utils import RetrievalSystem

# Settings
DEVICE_MAP = {"": "cuda:1"}

# Load data from create_groundtruth.py
df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
try:
    thinking_df = pd.read_csv("df_diagnosis_clinical.csv")
except FileNotFoundError:
    thinking_df = pd.DataFrame(columns=["stay_id"])

# DEBUG: Run on subset
df = df.head(2)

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

# Store original subset for consistent row alignment
original_subset = df.copy()

# Argument parsing for model selection
parser = argparse.ArgumentParser()
parser.add_argument("--4b", action="store_true")
parser.add_argument("--8b", action="store_true")
parser.add_argument("--rag", action="store_true")
parser.add_argument("--medrag", action="store_true")
args = parser.parse_args()
if not any(
    [
        args.__dict__["4b"],
        args.__dict__["8b"],
        args.__dict__["rag"],
        args.__dict__["medrag"],
    ]
):
    run_4b = True
    run_8b = True
    run_rag_8b = True
    run_medrag_8b = True
else:
    run_4b = args.__dict__["4b"]
    run_8b = args.__dict__["8b"]
    run_rag_8b = args.__dict__["rag"]
    run_medrag_8b = args.__dict__["medrag"]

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
        messages_4b, model="Qwen/Qwen3-4B", device_map=DEVICE_MAP
    )
    thinking_contents_4b, output_contents_4b = separate_thinking(results)

    # Update original subset with Qwen3-4B results
    original_subset["Qwen3_4B_diagnosis_clinical"] = pd.Series(output_contents_4b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "Qwen3_4B_diagnosis_clinical"]],
        on="stay_id",
        how="left",
    )

    # Update thinking dataframe with Qwen3-4B results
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
        messages_8b, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP
    )
    thinking_contents_8b, output_contents_8b = separate_thinking(results)
    original_subset = df.copy()
    original_subset["Qwen3_8B_diagnosis_clinical"] = pd.Series(output_contents_8b)
    full_df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "Qwen3_8B_diagnosis_clinical"]],
        on="stay_id",
        how="left",
    )
    thinking_8b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "Qwen3_8B_diagnosis_clinical": pd.Series(output_contents_8b),
            "Qwen3_8B_diagnosis_clinical_thinking": pd.Series(thinking_contents_8b),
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
                    initial_vitals=x["initial_vitals"],
                )
                + "\n====\nAdditional context:\n"
                + "\n\n".join(
                    (
                        collection.query(
                            query_texts=[
                                f"{x['HPI']}\n{x['patient_info']}\n{x['initial_vitals']}"
                            ]
                        ).get("documents", [[""]])
                        or [[""]]
                    )[0]
                ),
            },
        ],
        axis=1,
    ).to_list()
    results_rag = generate_responses(
        messages_rag, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP
    )
    thinking_contents_rag_8b, output_contents_rag_8b = separate_thinking(results_rag)
    original_subset["rag_Qwen3_8B_diagnosis_clinical"] = pd.Series(
        output_contents_rag_8b
    )
    full_df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "rag_Qwen3_8B_diagnosis_clinical"]],
        on="stay_id",
        how="left",
    )
    thinking_rag_8b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "rag_Qwen3_8B_diagnosis_clinical": pd.Series(output_contents_rag_8b),
            "rag_Qwen3_8B_diagnosis_clinical_thinking": pd.Series(
                thinking_contents_rag_8b
            ),
        }
    )
    thinking_df = thinking_df.merge(thinking_rag_8b_data, on="stay_id", how="outer")

if run_medrag_8b:
    print("Starting MedRAG Qwen3-8B model inference")
    retriever = RetrievalSystem("MedCPT", "MedCorp", "./MedRAG/corpus", cache=True)
    df["medrag_snippets"], df["medrag_scores"] = zip(*df.apply(
        lambda x: retriever.retrieve(
            f"{x['HPI']}\n{x['patient_info']}\n{x['initial_vitals']}", k=32, rrf_k=100
        ),
        axis=1,
    ))
    df["medrag_snippets"] = df.apply(
        lambda x: [
            "Document [{:d}] (Title: {:s}) {:s}".format(
                idx,
                x["medrag_snippets"][idx]["title"],
                x["medrag_snippets"][idx]["content"],
            )
            for idx in range(len(x["medrag_snippets"]))
        ],
        axis=1,
    )

    messages_medrag = df.apply(
        lambda x: [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt.format(
                    hpi=x["HPI"],
                    patient_info=x["patient_info"],
                    initial_vitals=x["initial_vitals"],
                )
                + "\n====\nAdditional context:\n"
                + "\n\n".join(x["medrag_snippets"]),
            },
        ],
        axis=1,
    ).to_list()
    results_medrag = generate_responses(
        messages_medrag, model="Qwen/Qwen3-8B", device_map=DEVICE_MAP
    )
    thinking_contents_medrag_8b, output_contents_medrag_8b = separate_thinking(
        results_medrag
    )
    original_subset["medrag_Qwen3_8B_diagnosis_clinical"] = pd.Series(
        output_contents_medrag_8b
    )
    full_df = pd.read_csv("MIMIC-IV-Ext-Diagnosis.csv")
    full_df = full_df.merge(
        original_subset[["stay_id", "medrag_Qwen3_8B_diagnosis_clinical"]],
        on="stay_id",
        how="left",
    )
    thinking_rag_8b_data = pd.DataFrame(
        {
            "stay_id": original_subset["stay_id"],
            "medrag_Qwen3_8B_diagnosis_clinical": pd.Series(output_contents_rag_8b),
            "medrag_Qwen3_8B_diagnosis_clinical_thinking": pd.Series(
                thinking_contents_rag_8b
            ),
        }
    )
    thinking_df = thinking_df.merge(thinking_rag_8b_data, on="stay_id", how="outer")

# Save final results
full_df.to_csv("MIMIC-IV-Ext-Diagnosis.csv", index=False)
thinking_df.to_csv("df_diagnosis_clinical.csv", index=False)
