"""
run_gemma.py  –  Case-note generation using Google Gemma.

Model  : google/gemma-2b-it  (default, ~2B)  OR  google/gemma-7b-it
         Set GEMMA_MODEL env var to override.

Run:
    python run_gemma.py --csv clean_data.csv --data_root /path/to/data \
                        --annotator N1 --max_rows 50

Note: Gemma requires accepting the licence on Hugging Face and
      logging in via  huggingface-cli login  (or HF_TOKEN env var).

Outputs:
    gemma_predictions.jsonl
    gemma_metrics.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_dataset, build_input_text
from utils.metrics import evaluate_predictions, print_results, save_results

MODEL_ID = os.environ.get("GEMMA_MODEL", "google/gemma-2b-it")


def build_prompt(facts: str, judgment: str) -> str:
    """Gemma instruct uses <start_of_turn> / <end_of_turn> markers."""
    user_msg = (
        "You are a legal expert assistant. "
        "Write a concise case note summarising the key facts, reasoning, and verdict.\n\n"
        f"Facts:\n{facts[:1500]}\n\nJudgment:\n{judgment[:1500]}"
    )
    return (
        "<start_of_turn>user\n"
        f"{user_msg}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def run(args):
    print(f"[INFO] Loading dataset …")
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
    dtype  = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cpu":
        model.to(device)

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
        generated = output[len(prompt):].strip()
        predictions.append(generated)
        references.append(row["case_note"])
        ids.append(row["id"])

    print()

    with open(args.output_jsonl, "w") as f:
        for cid, pred, ref in zip(ids, predictions, references):
            f.write(json.dumps({"id": cid, "prediction": pred, "reference": ref}) + "\n")
    print(f"[INFO] Predictions written to {args.output_jsonl}")

    results = evaluate_predictions(predictions, references)
    print_results(results, model_label=f"Gemma ({MODEL_ID})")
    save_results(results, args.output_metrics, model_label=f"Gemma ({MODEL_ID})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case-note generation with Gemma")
    parser.add_argument("--csv",            default="clean_data.csv")
    parser.add_argument("--data_root",      default=os.environ.get("DATA_ROOT", "."))
    parser.add_argument("--annotator",      default="N1", choices=["N1","N2","N3","N4"])
    parser.add_argument("--max_rows",       type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--output_jsonl",   default="gemma_predictions.jsonl")
    parser.add_argument("--output_metrics", default="gemma_metrics.json")
    args = parser.parse_args()
    run(args)
