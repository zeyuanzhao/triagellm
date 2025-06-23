## PREDICT SPECIATLY AND DIAGNOSIS GENERAL USER CASE

# Import libraries
import pandas as pd
from tqdm import tqdm
from transformers import pipeline
import time
import re
import torch
from torch.utils.data import DataLoader, Dataset

# Load data from create_ground_truth_specialty.py
df = pd.read_csv("MIMIC-IV-Ext-Diagnosis-Specialty.csv")

# Load Qwen3-4B model
model = "Qwen/Qwen3-4B"
# model = "Qwen/QwQ-32B"

generator = pipeline(
    "text-generation",
    model=model,
    torch_dtype=torch.float16,
    device_map={"": "cuda:1"},
    # device_map="auto",
    model_kwargs={
        "load_in_8bit": False,
        "load_in_4bit": False,
    },
)

# Setup tokenizer
if generator.tokenizer.pad_token is None:
    generator.tokenizer.pad_token = generator.tokenizer.eos_token
generator.tokenizer.padding_side = "left"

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

# Tokenize messages and get lengths
token_lens = [
    len(generator.tokenizer.apply_chat_template(msg, tokenize=True)) for msg in messages
]

# Sort messages by length
sorted_pairs = sorted(zip(messages, token_lens), key=lambda x: x[1])
messages_sorted, token_lens_sorted = zip(*sorted_pairs)

# Pack messages into batches based on token budget
max_batch_tokens = 12000
max_new_tokens = 2048

batches = []
current_batch = []
current_tokens = 0

for msg, tok_len in zip(messages_sorted, token_lens_sorted):
    total_len = tok_len + max_new_tokens
    if current_tokens + total_len > max_batch_tokens:
        batches.append(current_batch)
        current_batch = [msg]
        current_tokens = total_len
    else:
        current_batch.append(msg)
        current_tokens += total_len
if current_batch:
    batches.append(current_batch)

# Generate responses using dynamically packed batches
results = []
start_time = time.time()
for batch in tqdm(batches, desc="Generating responses"):
    batch_start = time.time()
    batch_results = generator(
        batch,
        batch_size=len(batch),
        max_new_tokens=max_new_tokens,
        return_full_text=False,
        clean_up_tokenization_spaces=True,
    )

    # DEBUG: Print token lengths
    # token_lens = [
    #     len(generator.tokenizer.apply_chat_template(msg, tokenize=True))
    #     for msg in batch
    # ]
    # print("Longest token length in batch: ", max(token_lens))
    # print("Average token length in batch: ", sum(token_lens) / len(token_lens))
    # print("Shortest token length in batch: ", min(token_lens))

    # DEBUG: Print time taken for batch
    batch_time = time.time() - batch_start
    print(
        f"Batch processed in {batch_time:.2f} seconds ({batch_time/len(batch):.2f}s per prompt)"
    )

    if batch_results:
        results.extend(batch_results)

# DEBUG: Print time taken per batch and per prompt
total_time = time.time() - start_time
print(f"Total generation time: {total_time:.2f} seconds for {len(messages)} prompts")
print(f"Average time per prompt: {total_time/len(messages):.2f} seconds")

# Separate thinking content
thinking_contents = []
output_contents = []

for result in results:
    try:
        if isinstance(result, list) and len(result) > 0:
            generated_text = result[0]["generated_text"]
        elif isinstance(result, dict):
            generated_text = result["generated_text"]
        else:
            generated_text = str(result)

        thinking_match = re.search(
            r"<think>\n(.+?)</think>", generated_text, flags=re.DOTALL
        )
        thinking_content = (
            thinking_match.group(1).strip() if thinking_match else "no thinking"
        )
        output_content = (
            generated_text[thinking_match.end() :].strip()
            if thinking_match
            else generated_text.strip()
        )

        thinking_contents.append(thinking_content)
        output_contents.append(output_content)
    except Exception as e:
        print(f"Error processing result: {e}")
        print(f"Result type: {type(result)}, Result: {result}")
        thinking_contents.append("error")
        output_contents.append("error")

df["diag_spec_Qwen3_4B"] = output_contents
df.to_csv("MIMIC-IV-Ext-Diagnosis-Specialty.csv", index=False)
