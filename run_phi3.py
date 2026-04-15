"""
run_phi3.py  –  Case-note generation using Microsoft Phi-3.

Model  : microsoft/Phi-3-mini-4k-instruct  (4k context, ~3.8B params)
         OR  microsoft/Phi-3-medium-4k-instruct  (14B) – set PHI3_MODEL env var

Run:
    python run_phi3.py --csv clean_data.csv --data_root /path/to/data \
                       --annotator N1 --max_rows 50 --batch_size 4

Outputs:
    phi3_predictions.jsonl   – per-case predictions
    phi3_metrics.json        – aggregated evaluation scores
"""

import argparse
import json
import os
import sys

# ── make utils importable when running as a top-level script ─────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_dataset, build_input_text
from utils.metrics import evaluate_predictions, print_results, save_results

MODEL_ID = os.environ.get("PHI3_MODEL", "microsoft/Phi-3-mini-4k-instruct")


def build_prompt(facts: str, judgment: str) -> str:
    """Phi-3 chat template."""
    user_msg = (
        "You are a legal expert. "
        "Given the facts and judgment of a court case, write a concise case note.\n\n"
        f"Facts:\n{facts[:1500]}\n\nJudgment:\n{judgment[:1500]}"
    )
    # Phi-3 instruct format
    return f"<|user|>\n{user_msg}<|end|>\n<|assistant|>\n"


def run(args):
    print(f"[INFO] Loading dataset from {args.csv} …")
    df = load_dataset(
        csv_path=args.csv,
        annotator=args.annotator,
        data_root=args.data_root,
        max_rows=args.max_rows,
    )
    print(f"[INFO] {len(df)} rows loaded.")

    print(f"[INFO] Loading model {MODEL_ID} …")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=False,
    )
    if device == "cpu":
        model = model.to(device)

    gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
    )

    predictions, references, ids = [], [], []

    for i, row in df.iterrows():
        print(f"  [{i+1}/{len(df)}] {row['id']}", end="\r")
        prompt = build_prompt(row["facts"], row["judgment"])
        output = gen(prompt)[0]["generated_text"]
        # strip the prompt prefix
        generated = output[len(prompt):].strip()
        predictions.append(generated)
        references.append(row["case_note"])
        ids.append(row["id"])

    print()

    # ── save per-case predictions ─────────────────────────────────────────────
    with open(args.output_jsonl, "w") as f:
        for cid, pred, ref in zip(ids, predictions, references):
            f.write(json.dumps({"id": cid, "prediction": pred, "reference": ref}) + "\n")
    print(f"[INFO] Predictions written to {args.output_jsonl}")

    # ── evaluate ──────────────────────────────────────────────────────────────
    results = evaluate_predictions(predictions, references)
    print_results(results, model_label=f"Phi-3 ({MODEL_ID})")
    save_results(results, args.output_metrics, model_label=f"Phi-3 ({MODEL_ID})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case-note generation with Phi-3")
    parser.add_argument("--csv",            default="clean_data.csv")
    parser.add_argument("--data_root",      default=os.environ.get("DATA_ROOT", "."))
    parser.add_argument("--annotator",      default="N1", choices=["N1","N2","N3","N4"])
    parser.add_argument("--max_rows",       type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--output_jsonl",   default="phi3_predictions.jsonl")
    parser.add_argument("--output_metrics", default="phi3_metrics.json")
    args = parser.parse_args()
    run(args)
