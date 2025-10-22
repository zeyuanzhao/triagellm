#!/usr/bin/env python3
"""Generate synthetic chain-of-thought rationales with the OpenAI Batch API."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
from dotenv import load_dotenv
from openai import APIStatusError, BadRequestError, OpenAI, RateLimitError

from cot_prompts import COT_SYSTEM_PROMPTS


@dataclass(frozen=True)
class TaskConfig:
    dataset_filename: str
    field_map: tuple[tuple[str, str], ...]
    id_column: str = "stay_id"


TASK_CONFIGS: dict[str, TaskConfig] = {
    "triage": TaskConfig(
        dataset_filename="train_triage.csv",
        field_map=(
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("Triage HPI (filter out bad info)", "triage_hpi"),
            ("Assigned ESI", "gt_acuity"),
        ),
    ),
    "specialty": TaskConfig(
        dataset_filename="train_specialty.csv",
        field_map=(
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("History of Present Illness", "hpi"),
            ("Past Medical History", "pmh"),
            ("Physical Exam", "physical"),
            ("Assigned Specialty", "gt_specialty"),
        ),
    ),
    "diagnosis": TaskConfig(
        dataset_filename="train_diagnosis.csv",
        field_map=(
            ("Patient Info", "patient_info"),
            ("Initial Vitals", "initial_vitals"),
            ("Chief Complaint", "chief_complaint"),
            ("Pain (0-10)", "pain"),
            ("History of Present Illness", "hpi"),
            ("Past Medical History", "pmh"),
            ("Physical Exam", "physical"),
            ("Confirmed Diagnoses", "gt_full_diagnosis"),
        ),
    ),
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH_DIR = PROJECT_ROOT / "data" / "cot_batches"
TERMINAL_STATUSES = {"cancelled", "completed", "expired", "failed"}


def normalize_request_counts(counts_obj: object) -> dict[str, int]:
    if not counts_obj:
        return {}
    if isinstance(counts_obj, dict):
        return counts_obj
    if hasattr(counts_obj, 'model_dump'):
        try:
            dumped = counts_obj.model_dump()  # type: ignore[attr-defined]
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    if hasattr(counts_obj, 'dict'):
        try:
            dumped = counts_obj.dict()  # type: ignore[attr-defined]
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    result: dict[str, int] = {}
    for key in ('total', 'completed', 'failed', 'in_progress', 'cancelling'):
        value = getattr(counts_obj, key, None)
        if isinstance(value, int):
            result[key] = value
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic reasoning traces for triage, specialty, or diagnosis "
            "tasks using the OpenAI batch Responses API."
        )
    )
    parser.add_argument("--task", required=True, choices=sorted(TASK_CONFIGS.keys()))
    parser.add_argument("--model", default="gpt-5", help="Model name to request (default: gpt-5)")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Number of samples per batch submission (default: 200)",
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
        default=DEFAULT_BATCH_DIR,
        help="Directory for intermediate batch payloads (default: data/cot_batches)",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=45,
        help="Seconds between status polls for an active batch (default: 45)",
    )
    parser.add_argument(
        "--max-wait",
        type=int,
        default=6 * 60 * 60,
        help="Maximum seconds to wait for a batch before aborting (default: 6 hours)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Ignore rows that already contain a completion in the output column",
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
    return parser.parse_args()


def coalesce(value: object) -> str:
    if value is None:
        return "Not provided."
    if isinstance(value, float) and math.isnan(value):
        return "Not provided."
    text = str(value).strip()
    return text if text else "Not provided."


def build_user_prompt(row: pd.Series, field_map: Sequence[tuple[str, str]]) -> str:
    sections: list[str] = []
    for label, column in field_map:
        value = coalesce(row.get(column))
        sections.append(f"==== {label} ====\n{value}")
    return "\n\n".join(sections)


def build_request_records(
    df_chunk: pd.DataFrame,
    config: TaskConfig,
    system_prompt: str,
    model: str,
    column_prefix: str,
    reasoning_summary: str,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for _, row in df_chunk.iterrows():
        stay_id = row[config.id_column]
        user_prompt = build_user_prompt(row, config.field_map)
        record = {
            "custom_id": f"{column_prefix}.{stay_id}",
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": model,
                "reasoning": {"summary": reasoning_summary},
                "input": [
                    {"role": "developer", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        }
        records.append(record)
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def submit_batch(
    client: OpenAI,
    jsonl_path: Path,
    description: str,
) -> tuple[object, object]:
    with jsonl_path.open("rb") as fh:
        input_file = client.files.create(file=fh, purpose="batch")
    batch = client.batches.create(
        input_file_id=input_file.id,
        endpoint="/v1/responses",
        completion_window="24h",
        metadata={"description": description},
    )
    return batch, input_file


def poll_batch(
    client: OpenAI,
    batch_id: str,
    poll_interval: int,
    max_wait: int,
) -> object:
    waited = 0
    while True:
        batch = client.batches.retrieve(batch_id)
        status = getattr(batch, "status", "unknown")
        counts_raw = getattr(batch, "request_counts", None)
        counts = normalize_request_counts(counts_raw)
        processed = counts.get("completed", 0)
        failed = counts.get("failed", 0)
        total = counts.get("total", 0)
        print(
            f"Batch {batch_id}: status={status} completed={processed}/{total} failed={failed}",
            flush=True,
        )
        if status in TERMINAL_STATUSES:
            return batch
        if waited >= max_wait:
            raise TimeoutError(f"Batch {batch_id} did not finish within {max_wait} seconds")
        time.sleep(poll_interval)
        waited += poll_interval


def download_batch_output(client: OpenAI, batch: object) -> list[dict[str, object]]:
    file_id = getattr(batch, "output_file_id", None)
    if not file_id:
        return []
    response = client.files.content(file_id)
    text = getattr(response, "text", "")
    results: list[dict[str, object]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError as exc:
            print(f"Could not parse line from batch output: {exc}: {line[:120]}", file=sys.stderr)
    return results


def extract_completion(entry: dict[str, object]) -> tuple[str | None, str | None, object | None]:
    error = entry.get("error")
    response = entry.get("response") if isinstance(entry, dict) else None
    if error:
        return None, None, error
    if not isinstance(response, dict):
        return None, None, {"message": "Missing response payload"}
    if response.get("status_code") != 200:
        return None, None, response

    body = response.get("body") or {}
    if body.get("error"):
        return None, None, body["error"]

    final_lines: list[str] = []
    reasoning_lines: list[str] = []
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


def should_reduce_batch(exc: Exception) -> bool:
    message = str(exc).lower()
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, APIStatusError) and getattr(exc, "status_code", None) == 429:
        return True
    if isinstance(exc, BadRequestError) and (
        "maximum context length" in message
        or "too many tokens" in message
        or "token limit" in message
    ):
        return True
    return False


def main() -> None:
    args = parse_args()
    load_dotenv()

    if args.task not in TASK_CONFIGS:
        raise ValueError(f"Unknown task: {args.task}")
    config = TASK_CONFIGS[args.task]
    system_prompt = COT_SYSTEM_PROMPTS[args.task]

    dataset_path = args.input_path or (PROJECT_ROOT / "data" / config.dataset_filename)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)

    column_prefix = args.output_column or f"{args.model.replace('-', '_')}_{args.task}_cot"
    output_column = column_prefix
    thinking_column = f"{column_prefix}_thinking"

    if output_column not in df.columns:
        df[output_column] = ""
    if thinking_column not in df.columns:
        df[thinking_column] = ""

    if args.skip_existing:
        pending_mask = df[output_column].astype(str).str.strip() == ""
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

    client = OpenAI()

    current_batch_size = max(1, min(args.batch_size, len(pending_indices)))
    pointer = 0
    failures: list[tuple[object, object]] = []

    while pointer < len(pending_indices):
        chunk_indices = pending_indices[pointer : pointer + current_batch_size]
        df_chunk = df.loc[chunk_indices]
        records = build_request_records(
            df_chunk,
            config,
            system_prompt,
            args.model,
            column_prefix,
            args.reasoning_summary,
        )

        timestamp = int(time.time())
        jsonl_name = (
            f"{args.task}_{chunk_indices[0]}_{chunk_indices[-1]}_{timestamp}.jsonl"
        )
        jsonl_path = args.output_dir / jsonl_name
        write_jsonl(jsonl_path, records)

        description = f"{args.task} {args.model} rows {chunk_indices[0]}-{chunk_indices[-1]}"
        try:
            print(
                f"Submitting batch with {len(chunk_indices)} records (rows {chunk_indices[0]}-{chunk_indices[-1]})",
                flush=True,
            )
            batch, _ = submit_batch(client, jsonl_path, description)
        except (RateLimitError, APIStatusError, BadRequestError) as exc:
            if should_reduce_batch(exc) and current_batch_size > 1:
                current_batch_size = max(1, current_batch_size // 2)
                print(
                    f"Submission throttled ({exc}). Reducing batch size to {current_batch_size} and retrying after {args.backoff_seconds}s.",
                    flush=True,
                )
                time.sleep(args.backoff_seconds)
                continue
            raise

        try:
            batch = poll_batch(client, batch.id, args.poll_interval, args.max_wait)
        except TimeoutError as exc:
            print(str(exc), file=sys.stderr)
            break

        output_entries = download_batch_output(client, batch)
        success_count = 0
        for entry in output_entries:
            custom_id = entry.get("custom_id") if isinstance(entry, dict) else None
            try:
                _, stay_part = (custom_id or "").split(".", 1)
            except ValueError:
                stay_part = None
            completion, reasoning, error = extract_completion(entry)
            if stay_part is None:
                failures.append((-1, error or entry))
                continue
            try:
                stay_id = int(stay_part)
            except ValueError:
                stay_id = stay_part
            row_index_candidates = df.index[df[config.id_column] == stay_id].tolist()
            if not row_index_candidates:
                failures.append((stay_id, {"message": "Row not found"}))
                continue
            row_index = row_index_candidates[0]
            if error is not None or completion is None:
                failures.append((stay_id, error or {"message": "Empty completion"}))
                continue
            df.at[row_index, output_column] = completion
            if reasoning is not None:
                df.at[row_index, thinking_column] = reasoning
            success_count += 1

        print(
            f"Batch {batch.id} completed: {success_count} successes, {len(output_entries) - success_count} issues",
            flush=True,
        )
        pointer += len(chunk_indices)
        remaining = len(pending_indices) - pointer
        if remaining == 0:
            break
        current_batch_size = max(1, min(args.batch_size, remaining))

    df.to_csv(dataset_path, index=False)

    if failures:
        print("Encountered issues for the following stay_ids:")
        for stay_id, error in failures:
            print(f" - {stay_id}: {error}")
        print("Please review the failures above.")
    else:
        print("Completed without request-level errors.")


if __name__ == "__main__":
    main()
