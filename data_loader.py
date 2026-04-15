import os
import re
import pandas as pd
from pathlib import Path

DEFAULT_DATA_ROOT = os.environ.get("DATA_ROOT", ".")


def _resolve_path(raw_value: str, data_root: str) -> str | None:
    if not isinstance(raw_value, str):
        return None
    normalised = raw_value.replace("\\", "/")
    normalised = re.sub("^(\\.\\.\\/)+", "", normalised)
    candidate = Path(data_root) / normalised
    return str(candidate) if candidate.exists() else None


def _read_file(path: str | None, fallback: str) -> str:
    if path is None:
        return fallback
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return fallback


def _clean_text(text: str) -> str:
    text = re.sub("[^\\x09\\x0A\\x0D\\x20-\\x7E\\u00A0-\\uFFFF]", " ", text)
    text = re.sub("[ \\t]+", " ", text)
    text = re.sub("\\n{3,}", "\n\n", text)
    return text.strip()


def load_dataset(
    csv_path: str = "clean_data.csv",
    annotator: str = "N1",
    data_root: str = DEFAULT_DATA_ROOT,
    max_rows: int | None = None,
) -> pd.DataFrame:
    df_raw = pd.read_csv(csv_path, nrows=max_rows)
    records = []
    for _, row in df_raw.iterrows():
        case_id = str(row.get("id", ""))
        facts_path = _resolve_path(str(row.get(f"Facts_{annotator}", "")), data_root)
        judg_path = _resolve_path(str(row.get(f"Judgement_{annotator}", "")), data_root)
        note_path = _resolve_path(str(row.get(f"Case_Note_{annotator}", "")), data_root)
        facts = _clean_text(_read_file(facts_path, f"[FACTS for {case_id}]"))
        judgment = _clean_text(_read_file(judg_path, f"[JUDGMENT for {case_id}]"))
        case_note = _clean_text(_read_file(note_path, f"[CASE NOTE for {case_id}]"))
        records.append(
            {
                "id": case_id,
                "facts": facts,
                "judgment": judgment,
                "case_note": case_note,
            }
        )
    return pd.DataFrame(records)


def build_input_text(facts: str, judgment: str, max_chars: int = 4000) -> str:
    budget = max_chars // 2
    f = facts[:budget]
    j = judgment[:budget]
    return f"generate case note:\nFacts: {f}\nJudgment: {j}"
