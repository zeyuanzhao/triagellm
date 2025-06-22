# LLM TO CREATE GROUND TRUTH FOR SPRCIALTY AND MERGE IT INTO THE DATASET

# Import libraries
import pandas as pd
from tqdm import tqdm
from transformers import pipeline
import transformers
import torch
import time
import re

# DEBUG: Logging
# transformers.logging.set_verbosity_info()

# DEBUG: function to monitor GPU usage
def print_gpu_utilization():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory allocated: {torch.cuda.memory_allocated(i)/1024**3:.2f} GB")
            print(f"  Memory reserved: {torch.cuda.memory_reserved(i)/1024**3:.2f} GB")
            print(f"  Memory free: {(torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_reserved(i))/1024**3:.2f} GB")
    else:
        print("CUDA not available")

# Load Data from mimic_iv_preprocessing.py
df = pd.read_csv('MIMIC-IV-Ext-Triage-Specialty-Diagnosis-Decision-Support.csv')

# DEBUG: only run for subset
# df = df.head(10)

# Convert the diagnosis rows into lists - data in columns are stored as strings but actually represent lists
df['primary_diagnosis'] = df['primary_diagnosis'].apply(lambda x: eval(x))

# Flatten all diagnoses
diagnoses = [diagnosis for sublist in df['primary_diagnosis'] for diagnosis in sublist]
unique_diagnosis = set(diagnoses)
unique_diagnosis = pd.DataFrame(unique_diagnosis, columns=['primary_diagnosis'])

# DEBUG: Print gpu status before loading the model
# print("GPU status before model loading:")
# print_gpu_utilization()

# Load Qwen3-4B model
model = "Qwen/Qwen3-4B"
# model = "Qwen/QwQ-32B"

generator = pipeline(
    "text-generation",
    model=model,
    torch_dtype=torch.float16,
    device_map={"": "cuda:0"},
    # device_map="auto",
    model_kwargs={
        "load_in_8bit": False,
        "load_in_4bit": False,
    }
)

# Setup tokenizer
if generator.tokenizer.pad_token is None:
    generator.tokenizer.pad_token = generator.tokenizer.eos_token
generator.tokenizer.padding_side = "left"

# DEBUG: Print gpu status after loading the model
# print("\nGPU status after model loading:")
# print_gpu_utilization()

# DEBUG: Print device mapping to confirm GPU usage
if hasattr(generator.model, 'hf_device_map'):
    print("\nModel device mapping:", generator.model.hf_device_map)
else:
    print("\nModel device:", next(generator.model.parameters()).device)

# Create system and user prompts
system_prompt = "You are an experienced healthcare professional with expertise in medical and clinical domains. Determine the medical specialty most appropriate for the patient to consult based on the diagnosis. Please analyze the given diagnosis and predict the medical specialty that would typically manage the condition associated with it. If the condition might be treated by multiple specialties, prioritize the one most likely to manage the majority of cases. Respond with the specialty name only. Give the specialty in a <specialty> tag. If you can't find a specialty return 'no answer' in a <specialty> tag."
# system_prompt = """You are an experienced healthcare professional with expertise in medical specialties. 

# Task: Determine the most appropriate medical specialty for the given diagnosis.

# Instructions:
# 1. Analyze the diagnosis carefully
# 2. Consider which specialty typically manages this condition
# 3. If multiple specialties could treat it, choose the primary/most common one
# 4. Respond with ONLY the specialty name in <specialty> tags
# 5. If you can't find a specialty, respond with <specialty>no answer</specialty>

# Examples:
# - Myocardial infarction → <specialty>Cardiology</specialty>
# - Pneumonia → <specialty>Pulmonology</specialty>
# - Fracture → <specialty>Orthopedics</specialty>"""
user_prompt = "Diagnosis: {diagnosis}"
messages = unique_diagnosis["primary_diagnosis"].apply(lambda x: [{"role": "system", "content": system_prompt},{"role": "user", "content": user_prompt.format(diagnosis=x)}]).tolist()

# Define batch size and max tokens
batch_size = 32
# batch_size = 16

max_tokens = 2048

# Generate responses using the model with a progress bar.
results = []
start_time = time.time()
for batch in tqdm([messages[i:i+batch_size] for i in range(0, len(messages), batch_size)], desc="Generating responses"):
    batch_start = time.time()
    batch_results = generator(
        batch, 
        batch_size=batch_size, 
        max_new_tokens=max_tokens,
        return_full_text=False,
        clean_up_tokenization_spaces=True,
    )
    
    # DEBUG: Print time taken for batch
    batch_time = time.time() - batch_start
    print(f"Batch processed in {batch_time:.2f} seconds ({batch_time/len(batch):.2f}s per prompt)")
    
    if batch_results:
        results.extend(batch_results)

# DEBUG: Print time taken per batch and per prompt
total_time = time.time() - start_time
print(f"Total generation time: {total_time:.2f} seconds for {len(messages)} prompts")
print(f"Average time per prompt: {total_time/len(messages):.2f} seconds")

# Extract specialty predictions and separate thinking content
specialty_predictions = []
thinking_contents = []

for result in results:
    try:
        if isinstance(result, list) and len(result) > 0:
            generated_text = result[0]['generated_text']
        elif isinstance(result, dict):
            generated_text = result['generated_text']
        else:
            generated_text = str(result)
        
        # Separate thinking and specialty content
        thinking_match = re.search(r"<think>\n(.+?)</think>", generated_text, flags=re.DOTALL)
        specialty_match = re.search(r"<specialty>(.+?)</specialty>", generated_text)

        thinking_content = thinking_match.group(1).strip() if thinking_match else "no thinking"
        specialty_content = specialty_match.group(1).strip() if specialty_match else "no answer"

        thinking_contents.append(thinking_content)
        specialty_predictions.append(specialty_content)
        
    except Exception as e:
        print(f"Error processing result: {e}")
        print(f"Result type: {type(result)}, Result: {result}")
        thinking_contents.append("error")
        specialty_predictions.append("error")

# Add specialty predictions to the DataFrame
unique_diagnosis["specialty_primary_diagnosis"] = specialty_predictions

# Save results to CSV
unique_diagnosis.to_csv('df_specialty_groundtruth.csv', index=False)

# Merge ground truth
# Parsing
def parse_response(specialty):
    # Parse whats in between <specialty> and </specialty> tag
    specialty = specialty.split('<specialty>')[-1].split('</specialty>')[0]
    return specialty

unique_diagnosis["specialty_primary_diagnosis"] = unique_diagnosis["specialty_primary_diagnosis"].apply(parse_response)

# Create a dictionary for fast lookup of specialties
diagnosis_to_specialty = pd.Series(unique_diagnosis.specialty_primary_diagnosis.values, index=unique_diagnosis.primary_diagnosis).to_dict()

# Function to map diagnosis list to a list of specialties
def get_specialties(diagnosis_list_column, specialty_look_up_dict):

    specialty_primary_diagnosis = diagnosis_list_column.apply(lambda diagnosis_list: [specialty_look_up_dict.get(diagnosis, 'Unknown Specialty') for diagnosis in diagnosis_list])
    
    return specialty_primary_diagnosis

# Assign each diagnosis in the list of diagnoses of each row a specialty as a ground truth
df['specialty_primary_diagnosis'] = get_specialties(df["primary_diagnosis"], diagnosis_to_specialty)

# Save files (triage, diag, spec)
df.to_csv('df_mimic_iv_ext_triage_diag_spec.csv', index=False)

# Create Dataset for each modality (Specialty and Diagnosis, Triage)
df_diag_spec = df.copy()
df_triage = df.copy()

# Cleaning the Dataframe for clarity
df_diag_spec  = df_diag_spec.drop(columns=["subject_id", "hadm_id", "pain", "chiefcomplaint", "tests", "triage", "icd_code", "icd_title", "icd_version"], inplace=False)
df_triage  = df_triage.drop(columns=["subject_id", "hadm_id", "pain", "chiefcomplaint", "tests", "icd_code", "icd_title", "icd_version", "diagnosis", "primary_diagnosis", "secondary_diagnosis", "specialty_primary_diagnosis"], inplace=False)

# Save files
df_diag_spec.to_csv('MIMIC-IV-Ext-Diagnosis-Specialty.csv', index=False)
df_triage.to_csv('MIMIC-IV-Ext-Triage.csv', index=False)
