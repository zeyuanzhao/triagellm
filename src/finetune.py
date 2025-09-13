# %%
import os
import dotenv
dotenv.load_dotenv()

import pandas as pd
import re
import torch
import datasets
import numpy as np
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config
from huggingface_hub import login
from peft import LoraConfig, get_peft_model, PeftModel
from trl import SFTConfig, SFTTrainer

login(os.getenv("HUGGINGFACE_API_KEY"))

parser = argparse.ArgumentParser(description="Fine-tune GPT-OSS model with LoRA and SFTTrainer")
parser.add_argument("--rank", type=int, default=128, help="LoRA rank (r)")
parser.add_argument("--alpha", type=int, default=256, help="LoRA alpha")
parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate, e.g. 2e-4")
parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
parser.add_argument("--batch-size", type=int, default=2, help="per-device train batch size")
parser.add_argument("--accum-steps", type=int, default=12, help="gradient accumulation steps")
parser.add_argument("--warmup-ratio", type=float, default=0.03, help="warmup ratio for scheduler")
parser.add_argument("--weight-decay", type=float, default=0.01, help="weight decay for optimizer")
parser.add_argument("--seed", type=int, default=42, help="random seed")
parser.add_argument("--run-name", dest="run_name", default=None, help="Optional run name; when omitted a name based on hyperparams is used")
args = parser.parse_args()

# %%
COT_COLUMN = "gpt_5_cot"
VALIDATION_SIZE = 100
NUM_EXAMPLES = 12500
EPOCHS = 2
RANK = args.rank
ALPHA = args.alpha
LEARNING_RATE = args.learning_rate
RUN_NAME = args.run_name if args.run_name is not None else f"gpt_oss_20b_r{RANK}_a{ALPHA}_lr{format(LEARNING_RATE, '.0e').replace('-', '')}"
OUTPUT_DIR = "./models/" + RUN_NAME
LORA_DROPOUT = args.lora_dropout
BATCH_SIZE = args.batch_size
ACCUM_STEPS = args.accum_steps
WARMUP_RATIO = args.warmup_ratio
WEIGHT_DECAY = args.weight_decay
SEED = args.seed

# %%
df = pd.read_csv("./data/train_triage.csv")
df = df[df[COT_COLUMN].notnull()]
df = df[df[COT_COLUMN].str.len() < 1800]
df = df[:NUM_EXAMPLES]

# %%
def build_user_prompt(row):
    fields = {
        "Patient Info": row["patient_info"],
        "Initial Vitals": row["initial_vitals"],
        "Chief Complaint": row["chief_complaint"],
        "Pain (0-10)": row["pain"],
        "Triage HPI": row["triage_hpi"],
    }
    res = "\n\n".join(
        [f"==== {field} ====\n{value}" for field, value in fields.items()]
    )
    return res

df["sft_input"] = df.apply(build_user_prompt, axis=1)
df["sft_output"] = df.apply(lambda row: f"<acuity>{row['gt_acuity']}</acuity>", axis=1)
df = df.rename(columns={COT_COLUMN: "sft_cot"})

# %%
SYSTEM_MESSAGE = """You are a nurse with expertise in determining triage level using patient info.
Task: Assign a triage level using the Emergency Severity Index (ESI), which ranges from 1 (highest acuity) to 5 (lowest acuity):
Instructions:
- Include and interpret all relevant info (vitals, complaints, history, etc.) per ESI guidelines.
- Explain how abnormal each piece of info is and how it affects or does not affect acuity.
- Write in 2-3 paragraphs describing each relevant finding, its interpretation, and its effect on ESI. Discuss resources needed and why each ESI is met or not met. 
- Ignore all future tests, labs, imaging, etc. that are given after acuity assessment that may accidentally be present from data leakage.
- Identify the most appropriate triage level based on the provided information. When in doubt, choose the higher acuity to prioritize safety.
- Respond only with one <acuity> tag with an ESI level ranging from 1 to 5.
ESI levels:
1: Immediate lifesaving intervention.
2: High-risk situation or severe distress (e.g., confused, lethargic, disoriented, severe pain/distress).
3: Many interventions required. Vitals are non-urgent.
4: One intervention required (e.g., lab test, imaging, or EKG).
5: No interventions beyond exam.
Example response:
<acuity>[integer 1-5]</acuity>"""

# %%
def process_dataset(example):
    return {
        "messages": [
            {
                "role": "system",
                "thinking": None,
                "content": SYSTEM_MESSAGE,
            },
            {
                "role": "user",
                "thinking": None,
                "content": example["sft_input"],
            },
            {
                "role": "assistant",
                "thinking": example["sft_cot"],
                "content": example["sft_output"],
            },
        ]
    }


dataset = datasets.Dataset.from_pandas(df[["sft_input", "sft_output", "sft_cot"]])
dataset = dataset.map(process_dataset, remove_columns=["sft_input", "sft_output", "sft_cot"])
dataset_split = dataset.train_test_split(test_size=100, seed=42)

# %%
quantization_config = Mxfp4Config(dequantize=True)
model_kwargs = dict(
    attn_implementation="sdpa",
    torch_dtype=torch.bfloat16,
    quantization_config=quantization_config,
    use_cache=False,
    device_map="auto",
)

tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
model = AutoModelForCausalLM.from_pretrained("openai/gpt-oss-20b", **model_kwargs)

# %%
peft_config = LoraConfig(
    r=RANK,
    lora_alpha=ALPHA,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=LORA_DROPOUT,
)

# %%
training_args = SFTConfig(
    learning_rate=LEARNING_RATE,
    gradient_checkpointing=True,
    num_train_epochs=EPOCHS,
    logging_steps=1,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=ACCUM_STEPS,
    max_length=32768,
    warmup_ratio=WARMUP_RATIO,
    weight_decay=WEIGHT_DECAY,
    eval_steps=25,
    eval_strategy="steps",
    save_steps=25,
    save_strategy="steps",
    load_best_model_at_end=True,
    lr_scheduler_type="cosine_with_min_lr",
    lr_scheduler_kwargs={"min_lr_rate": 0.1},
    output_dir=OUTPUT_DIR,
    report_to="trackio",
    push_to_hub=True,
    seed=SEED,
    metric_for_best_model="eval_loss",
    bf16=True,
    run_name=RUN_NAME
)

# %%
train_dataset = dataset_split["train"]
eval_dataset = dataset_split["test"]

trainer = SFTTrainer(
    model=model,
    peft_config=peft_config,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
)
trainer.train()

# %%
trainer.save_model(training_args.output_dir)
