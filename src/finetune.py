# CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python src/finetune.py --rank 256 --alpha 512 --learning-rate 4e-4 > logs/finetune_triage_oss_r256_a512_lr4e04.log 2>&1 &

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
from templates import SYSTEM_TEMPLATES

login(os.getenv("HUGGINGFACE_API_KEY"))

parser = argparse.ArgumentParser(
    description="Fine-tune GPT-OSS model with LoRA and SFTTrainer"
)
parser.add_argument("--rank", type=int, default=128, help="LoRA rank (r)")
parser.add_argument("--alpha", type=int, default=256, help="LoRA alpha")
parser.add_argument(
    "--learning-rate", type=float, default=2e-4, help="Learning rate, e.g. 2e-4"
)
parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
parser.add_argument(
    "--batch-size", type=int, default=2, help="per-device train batch size"
)
parser.add_argument(
    "--accum-steps", type=int, default=12, help="gradient accumulation steps"
)
parser.add_argument(
    "--warmup-ratio", type=float, default=0.03, help="warmup ratio for scheduler"
)
parser.add_argument(
    "--weight-decay", type=float, default=0.01, help="weight decay for optimizer"
)
parser.add_argument("--seed", type=int, default=42, help="random seed")
parser.add_argument("--task", type=str, default="triage", help="Task to fine-tune on")
parser.add_argument(
    "--data-path", type=str, default=None, help="Path to training data CSV"
)
parser.add_argument(
    "--run-name",
    dest="run_name",
    default=None,
    help="Optional run name; when omitted a name based on hyperparams is used",
)
parser.add_argument(
    "--num-examples", type=int, default=1000, help="Number of training examples to use"
)
parser.add_argument(
    "--epochs", type=int, default=1, help="Number of training epochs"
)
parser.add_argument(
    "--validation-size", type=int, default=100, help="Number of validation examples"
)
parser.add_argument(
    "--length-limit", type=int, default=3000, help="Maximum length of COT in characters"
)
parser.add_argument(
    "--cot-column", type=str, default="gpt_5_cot", help="Column name for COT data"
)
args = parser.parse_args()

# %%
TASK = args.task
DATA_PATH = args.data_path if args.data_path is not None else f"./data/train_{TASK}.csv"
COT_COLUMN = args.cot_column
VALIDATION_SIZE = args.validation_size
NUM_EXAMPLES = args.num_examples
EPOCHS = args.epochs
RANK = args.rank
ALPHA = args.alpha
LEARNING_RATE = args.learning_rate
RUN_NAME = (
    args.run_name
    if args.run_name is not None
    else f"gpt_oss_20b_{TASK}_r{RANK}_a{ALPHA}_lr{format(LEARNING_RATE, '.0e').replace('-', '')}"
)
OUTPUT_DIR = "./models/" + RUN_NAME
LORA_DROPOUT = args.lora_dropout
BATCH_SIZE = args.batch_size
ACCUM_STEPS = args.accum_steps
WARMUP_RATIO = args.warmup_ratio
WEIGHT_DECAY = args.weight_decay
SEED = args.seed
LENGTH_LIMIT = args.length_limit
# %%
df = pd.read_csv(DATA_PATH)
df = df[df[COT_COLUMN].notnull()]
df = df[df[COT_COLUMN].str.len() < LENGTH_LIMIT]
df = df[:NUM_EXAMPLES]

# %%
TASK_CONFIGS = {
    "triage": {
        "output_column": "gt_acuity",
        "tag": "acuity",
        "field_map": (
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("Triage HPI (filter out bad info)", "triage_hpi"),
        ),
    },
    "specialty": {
        "output_column": "gt_specialty",
        "tag": "specialty",
        "field_map": (
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("History of Present Illness", "hpi"),
            ("Past Medical History", "pmh"),
            ("Physical Exam", "physical"),
        ),
    },
    "diagnosis": {
        "output_column": "gt_diagnosis",
        "tag": "diagnosis",
        "field_map": (
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("History of Present Illness", "hpi"),
            ("Past Medical History", "pmh"),
            ("Physical Exam", "physical"),
        ),
    },
}


def build_user_prompt(row, task=args.task):
    fields = TASK_CONFIGS[task]["field_map"]
    res = "\n\n".join([f"==== {field} ====\n{row[value]}" for field, value in fields])
    return res


df["sft_input"] = df.apply(build_user_prompt, axis=1)
df["sft_output"] = df.apply(
    lambda row: f"<{TASK_CONFIGS[args.task]['tag']}>{row[TASK_CONFIGS[args.task]['output_column']]}</{TASK_CONFIGS[args.task]['tag']}>",
    axis=1,
)
df = df.rename(columns={COT_COLUMN: "sft_cot"})

# %%
SYSTEM_MESSAGE = SYSTEM_TEMPLATES[args.task]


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
dataset = dataset.map(
    process_dataset, remove_columns=["sft_input", "sft_output", "sft_cot"]
)
dataset_split = dataset.train_test_split(test_size=VALIDATION_SIZE, seed=42)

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
    run_name=RUN_NAME,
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
