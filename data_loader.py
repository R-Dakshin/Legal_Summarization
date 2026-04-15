"""
data_loader.py  –  Shared utility for loading the legal case dataset.

The CSV stores file-paths like  ..\\data\\dataset\\facts\\N1\\f_0_n1.txt
The actual text files are expected to sit relative to a DATA_ROOT that
you configure via the DATA_ROOT environment variable or the DEFAULT below.

If the text files are unavailable (e.g. paths don't resolve), the loader
falls back to using the column value itself as a stub so the pipeline
still runs end-to-end for testing.

Usage:
    from utils.data_loader import load_dataset
    df = load_dataset(csv_path="clean_data.csv", annotator="N1", max_rows=None)
    # df has columns: id, facts, judgment, case_note
"""

import os
import re
import pandas as pd
from pathlib import Path

# ── configure this to point at the root that contains the 'data' folder ──────
DEFAULT_DATA_ROOT = os.environ.get("DATA_ROOT", ".")   # change as needed


def _resolve_path(raw_value: str, data_root: str) -> str | None:
    """
    raw_value is something like  ..\\data\\dataset\\facts\\N1\\f_0_n1.txt
    We strip the leading  ..\\  (or ../)  and join with data_root.
    Returns None if the file doesn't exist.
    """
    if not isinstance(raw_value, str):
        return None
    # normalise Windows separators → posix
    normalised = raw_value.replace("\\", "/")
    # strip leading  ../  or  ../../  etc.
    normalised = re.sub(r"^(\.\.\/)+", "", normalised)
    candidate = Path(data_root) / normalised
    return str(candidate) if candidate.exists() else None


def _read_file(path: str | None, fallback: str) -> str:
    """Read a text file; return fallback string if path is None or unreadable."""
    if path is None:
        return fallback
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return fallback


def _clean_text(text: str) -> str:
    """Basic noise removal: collapse whitespace, strip control chars."""
    # remove non-printable except newline/tab
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]", " ", text)
    # collapse runs of whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_dataset(
    csv_path: str = "clean_data.csv",
    annotator: str = "N1",          # one of N1 / N2 / N3 / N4
    data_root: str = DEFAULT_DATA_ROOT,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
        id          – case identifier
        facts       – raw facts text
        judgment    – raw judgment text
        case_note   – ground-truth case note
    """
    df_raw = pd.read_csv(csv_path, nrows=max_rows)

    records = []
    for _, row in df_raw.iterrows():
        case_id = str(row.get("id", ""))

        facts_path = _resolve_path(str(row.get(f"Facts_{annotator}", "")), data_root)
        judg_path  = _resolve_path(str(row.get(f"Judgement_{annotator}", "")), data_root)
        note_path  = _resolve_path(str(row.get(f"Case_Note_{annotator}", "")), data_root)

        facts     = _clean_text(_read_file(facts_path,  f"[FACTS for {case_id}]"))
        judgment  = _clean_text(_read_file(judg_path,   f"[JUDGMENT for {case_id}]"))
        case_note = _clean_text(_read_file(note_path,   f"[CASE NOTE for {case_id}]"))

        records.append({"id": case_id, "facts": facts,
                         "judgment": judgment, "case_note": case_note})

    return pd.DataFrame(records)


def build_input_text(facts: str, judgment: str, max_chars: int = 4000) -> str:
    """
    Construct the model input string from facts + judgment.
    Truncates each half proportionally when total exceeds max_chars.
    """
    budget = max_chars // 2
    f = facts[:budget]
    j = judgment[:budget]
    return f"generate case note:\nFacts: {f}\nJudgment: {j}"
