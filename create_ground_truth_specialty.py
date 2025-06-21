# LLM TO CREATE GROUND TRUTH FOR SPRCIALTY AND MERGE IT INTO THE DATASET

# Import libraries
import pandas as pd
from tqdm import tqdm
from transformers import pipeline

# Load Data from mimic_iv_preprocessing.py
df = pd.read_csv('MIMIC-IV-Ext-Triage-Specialty-Diagnosis-Decision-Support.csv')

# DEBUG: ONLY RUN FOR A SMALL SAMPLE
df = df.head(5)

# Convert the diagnosis rows into lists - data in columns are stored as strings but actually represent lists
df['primary_diagnosis'] = df['primary_diagnosis'].apply(lambda x: eval(x))

# Flatten all diagnoses
diagnoses = [diagnosis for sublist in df['primary_diagnosis'] for diagnosis in sublist]
unique_diagnosis = set(diagnoses)
unique_diagnosis = pd.DataFrame(unique_diagnosis, columns=['primary_diagnosis'])

# Define the prompt template
prompt = """You are an experienced healthcare professional with expertise in medical and clinical domains. Determine the medical specialty most appropriate for the patient to consult based on the diagnosis. Please analyze the given diagnosis and predict the medical specialty that would typically manage the condition associated with it. If the condition might be treated by multiple specialties, prioritize the one most likely to manage the majority of cases. Respond with the specialty name only. Give the specialty in a <specialty> tag. If you can't find a specialty return 'no answer' in a <specialty> tag.
Diagnosis: {diagnosis}."""

# Get Qwen QwQ-32B model
pipe = pipeline("text-generation", model="Qwen/QwQ-32B", device_map="auto")

# Run LLM (Qwen QwQ-32B) to retrieve ground truth specialties
tqdm.pandas()
unique_diagnosis["specialty_primary_diagnosis"] = unique_diagnosis["primary_diagnosis"].progress_apply(lambda diagnosis: pipe(prompt.format(diagnosis=diagnosis)))
unique_diagnosis.to_csv('df_specialty_groundtruth.csv', index=False)

