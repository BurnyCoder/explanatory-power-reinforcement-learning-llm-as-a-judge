"""Timestamped verbatim logging utilities for prompts, model outputs, and metrics.

Global context:
    Guarantees complete auditability across every local policy generation and
    LLM-as-a-Judge call by streaming full, untruncated prompts and outputs to
    both stdout (real time) and timestamped files under `logs/`.

References:
    - Python logging documentation: https://docs.python.org/3/library/logging.html
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp with millisecond precision."""
    # Local explanation: Millisecond UTC timestamps allow exact ordering across
    # parallel training telemetry and judge-evaluation streams.
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def setup_run_logger(run_id: str, logs_dir: Path) -> tuple[logging.Logger, Path, Path]:
    """Configure a logger writing both to real-time stdout and a timestamped log file.

    Returns:
        Tuple of `(logger, text_log_path, verbatim_jsonl_path)`.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    text_log_path = logs_dir / f"{run_id}_{stamp}.log"
    verbatim_jsonl_path = logs_dir / f"{run_id}_{stamp}_llm_io.jsonl"

    logger_name = f"ep_grpo.{run_id}.{stamp}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Local explanation: Attach both a UTF-8 file handler and an unbuffered stdout
    # stream handler so long training runs are observable in real time without truncation.
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    file_handler = logging.FileHandler(text_log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, text_log_path, verbatim_jsonl_path


def log_verbatim_llm_io(
    jsonl_path: Path,
    logger: logging.Logger | None,
    *,
    role: str,
    model_id: str,
    prompt_text: str,
    output_text: str,
    metadata: dict[str, Any] | None = None,
    echo_stdout: bool = True,
) -> None:
    """Persist a full, untruncated LLM prompt and output pair with UTC timestamp.

    Global context:
        Every policy rollout and judge evaluation passes through this function so
        no prompt or completion is ever silently truncated when inspecting logs.
    """
    record = {
        "timestamp_utc": utc_timestamp(),
        "role": role,
        "model_id": model_id,
        "prompt": prompt_text,
        "output": output_text,
        "metadata": metadata or {},
    }
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    # Local explanation: Flush immediately on every line so logs survive crashes/restarts.
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()

    if echo_stdout and logger is not None:
        logger.info(
            "LLM_IO [%s | %s]\n--- PROMPT ---\n%s\n--- OUTPUT ---\n%s\n--- END LLM_IO ---",
            role,
            model_id,
            prompt_text,
            output_text,
        )


def append_telemetry_jsonl(telemetry_path: Path, payload: dict[str, Any]) -> None:
    """Append one timestamped training/eval metric record for the live dashboard."""
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    enriched = {"timestamp_utc": utc_timestamp(), **payload}
    with telemetry_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")
        fh.flush()
