import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import APIStatusError, BadRequestError, OpenAI, RateLimitError

from cot_prompts import COT_SYSTEM_PROMPTS


TASK_CONFIGS = {
    "triage": {
        "data_file": "train_triage.csv",
        "field_map": (
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("Triage HPI (filter out bad info)", "triage_hpi"),
            ("Assigned ESI", "gt_acuity"),
        ),
    },
    "specialty": {
        "data_file": "train_specialty.csv",
        "field_map": (
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("History of Present Illness", "hpi"),
            ("Past Medical History", "pmh"),
            ("Physical Exam", "physical"),
            ("Assigned Specialty", "gt_specialty"),
        ),
    },
    "diagnosis": {
        "data_file": "train_diagnosis.csv",
        "field_map": (
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("History of Present Illness", "hpi"),
            ("Past Medical History", "pmh"),
            ("Physical Exam", "physical"),
            ("Confirmed Diagnoses", "gt_full_diagnosis"),
        ),
    },
}


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic reasoning traces for triage, specialty, or diagnosis "
            "tasks using the OpenAI realtime Responses API."
        )
    )
    parser.add_argument("--task", required=True, choices=sorted(TASK_CONFIGS.keys()))
    parser.add_argument(
        "--model", default="gpt-5", help="Model name to request (default: gpt-5)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Number of samples to process per save cycle (default: 200)",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="0-based offset into the filtered dataset before batching",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional cap on the total number of rows to process after --start",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Override the default dataset path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "cot_outputs",
        help="(Deprecated) Directory retained for CLI compatibility",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite rows that already contain a completion in the output column",
    )
    parser.add_argument(
        "--reasoning-summary",
        default="detailed",
        help="Value for the Responses reasoning.summary parameter (default: detailed)",
    )
    parser.add_argument(
        "--backoff-seconds",
        type=int,
        default=60,
        help="Base sleep duration after throttling before retrying (default: 60)",
    )
    parser.add_argument(
        "--output-column",
        default=None,
        help="Custom name for the completion column (defaults to <model>_<task>_cot)",
    )
    parser.add_argument(
        "--parallelism",
        type=int,
        default=4,
        help="Maximum number of concurrent API calls (default: 4)",
    )
    return parser.parse_args()


def response_to_dict(response):
    if hasattr(response, "model_dump"):
        return response.model_dump()
    if hasattr(response, "to_dict"):
        return response.to_dict()
    if isinstance(response, dict):
        return response
    return {}


def extract_completion(entry):
    payload = response_to_dict(entry)

    if "response" in payload and isinstance(payload["response"], dict):
        payload = payload["response"]
    if payload.get("error"):
        return None, None, payload["error"]
    if payload.get("status_code") and payload["status_code"] != 200:
        return None, None, payload

    body = payload.get("body", {}) if isinstance(payload.get("body"), dict) else payload

    final_lines = []
    reasoning_lines = []
    for block in body.get("output", []):
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "reasoning":
            summaries = block.get("summary") or []
            for item in summaries:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        reasoning_lines.append(text.strip())
            reasoning_steps = block.get("reasoning") or []
            for item in reasoning_steps:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        reasoning_lines.append(text.strip())
        elif block_type == "message":
            for segment in block.get("content", []) or []:
                if isinstance(segment, dict) and segment.get("type") == "output_text":
                    text = segment.get("text", "")
                    if text:
                        final_lines.append(text)
    final_text = "\n".join(line.strip() for line in final_lines if line.strip())
    reasoning_text = "\n\n".join(line for line in reasoning_lines if line)
    return final_text or None, reasoning_text or None, None


def build_user_prompt(row, field_map):
    sections = []
    for label, column in field_map:
        value = row.get(column)
        sections.append(f"==== {label} ====\n{value}")
    return "\n\n".join(sections)


def request_completion(client, system_prompt, user_prompt, model, reasoning_summary):
    return client.responses.create(
        model=model,
        reasoning={"summary": reasoning_summary},
        input=[
            {"role": "developer", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )


def should_retry(exc):
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        if status in {429, 500, 503}:
            return True
    return False


def process_row(
    client,
    row_index,
    row,
    field_map,
    system_prompt,
    model,
    reasoning_summary,
    backoff_seconds,
    max_attempts,
):
    stay_id = row["stay_id"]
    user_prompt = build_user_prompt(row, field_map)
    attempts = 0

    while attempts < max_attempts:
        attempts += 1
        try:
            response = request_completion(
                client,
                system_prompt,
                user_prompt,
                model,
                reasoning_summary,
            )
            completion, reasoning, error = extract_completion(response)
            if error is not None or completion is None:
                if error is None:
                    error = {"message": "Empty completion"}
                return row_index, stay_id, None, None, error
            return row_index, stay_id, completion, reasoning, None
        except (RateLimitError, APIStatusError) as exc:
            if should_retry(exc) and attempts < max_attempts:
                sleep_for = backoff_seconds * attempts
                print(
                    f"Request for stay_id {stay_id} throttled ({exc}). Retrying after {sleep_for}s.",
                    flush=True,
                )
                time.sleep(sleep_for)
                continue
            return row_index, stay_id, None, None, {"message": str(exc)}

        except Exception as exc:  # noqa: BLE001
            return row_index, stay_id, None, None, {"message": f"Unhandled error: {exc}"}

    return row_index, stay_id, None, None, {"message": "Max retry attempts exceeded"}


def main():
    load_dotenv()
    args = parse_args()

    if args.task not in TASK_CONFIGS:
        raise ValueError(f"Unknown task: {args.task}")
    config = TASK_CONFIGS[args.task]
    system_prompt = COT_SYSTEM_PROMPTS[args.task]

    dataset_path = args.input_path or (PROJECT_ROOT / "data" / config["data_file"])
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)

    column_prefix = (
        args.output_column or f"{args.model.replace('-', '_')}_{args.task}_cot"
    )
    output_column = column_prefix
    thinking_column = f"{column_prefix}_thinking"

    if output_column not in df.columns:
        df[output_column] = ""
    if thinking_column not in df.columns:
        df[thinking_column] = ""

    if not args.overwrite:
        output_col = df[output_column].astype(str).str.strip()
        pending_mask = output_col == ("nan" or "")
    else:
        pending_mask = pd.Series(True, index=df.index)

    pending_indices = df.index[pending_mask].tolist()
    if args.start:
        pending_indices = pending_indices[args.start :]
    if args.max_records is not None:
        pending_indices = pending_indices[: args.max_records]

    if not pending_indices:
        print("No rows left to process.")
        return

    if args.parallelism < 1:
        raise ValueError("--parallelism must be at least 1")

    client = OpenAI()

    current_batch_size = max(1, min(args.batch_size, len(pending_indices)))
    pointer = 0
    failures = []
    max_attempts = 5

    while pointer < len(pending_indices):
        chunk_indices = pending_indices[pointer : pointer + current_batch_size]
        df_chunk = df.loc[chunk_indices]
        print(
            f"Processing {len(chunk_indices)} records (rows {chunk_indices[0]}-{chunk_indices[-1]})",
            flush=True,
        )

        chunk_successes = 0
        max_workers = min(args.parallelism, len(chunk_indices))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    process_row,
                    client,
                    row_index,
                    row,
                    config["field_map"],
                    system_prompt,
                    args.model,
                    args.reasoning_summary,
                    args.backoff_seconds,
                    max_attempts,
                )
                for row_index, row in df_chunk.iterrows()
            ]

            for future in as_completed(futures):
                row_index, stay_id, completion, reasoning, error = future.result()
                if error is not None or completion is None:
                    failures.append((stay_id, error or {"message": "Empty completion"}))
                    continue

                df.at[row_index, output_column] = completion
                if reasoning is not None:
                    df.at[row_index, thinking_column] = reasoning
                chunk_successes += 1

        print(
            f"Chunk rows {chunk_indices[0]}-{chunk_indices[-1]} completed: {chunk_successes} successes, {len(chunk_indices) - chunk_successes} issues",
            flush=True,
        )
        pointer += len(chunk_indices)
        remaining = len(pending_indices) - pointer
        if remaining == 0:
            break
        current_batch_size = max(1, min(args.batch_size, remaining))

        df.to_csv(dataset_path, index=False)

    df.to_csv(dataset_path, index=False)

    if failures:
        print("Encountered issues for the following stay_ids:")
        for stay_id, error in failures:
            print(f" - {stay_id}: {error}")
    else:
        print("Completed without request-level errors.")


if __name__ == "__main__":
    main()
