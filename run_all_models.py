from __future__ import annotations
import argparse
import csv
import json
import os
import subprocess
import sys
from typing import Dict, List

MODEL_SCRIPTS = [
    {
        "name": "Phi-3",
        "script": "run_phi3.py",
        "metrics": "phi3_metrics.json",
        "trainable": False,
    },
    {
        "name": "Gemma",
        "script": "run_gemma.py",
        "metrics": "gemma_metrics.json",
        "trainable": False,
    },
    {
        "name": "Mistral",
        "script": "run_mistral.py",
        "metrics": "mistral_metrics.json",
        "trainable": False,
    },
    {
        "name": "LLaMA-3",
        "script": "run_llama3.py",
        "metrics": "llama3_metrics.json",
        "trainable": False,
    },
    {
        "name": "LED",
        "script": "run_led.py",
        "metrics": "led_metrics.json",
        "trainable": True,
    },
    {
        "name": "Longformer",
        "script": "run_longformer.py",
        "metrics": "longformer_metrics.json",
        "trainable": True,
    },
    {
        "name": "Legal-BERT",
        "script": "run_legalbert.py",
        "metrics": "legalbert_metrics.json",
        "trainable": True,
    },
    {
        "name": "Pegasus",
        "script": "run_pegasus.py",
        "metrics": "pegasus_metrics.json",
        "trainable": True,
    },
    {
        "name": "BART",
        "script": "run_bart.py",
        "metrics": "bart_metrics.json",
        "trainable": True,
    },
    {
        "name": "T5",
        "script": "run_t5.py",
        "metrics": "t5_metrics.json",
        "trainable": True,
    },
    {
        "name": "BERT-finetune",
        "script": "run_bert_finetune.py",
        "metrics": "bert_metrics.json",
        "trainable": True,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all model scripts and display metric summaries."
    )
    parser.add_argument("--csv", default="clean_data.csv")
    parser.add_argument("--data_root", default=os.environ.get("DATA_ROOT", "."))
    parser.add_argument("--annotator", default="N1", choices=["N1", "N2", "N3", "N4"])
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument(
        "--do_train",
        action="store_true",
        help="Fine-tune trainable models before evaluation.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rerun of scripts even if metrics already exist.",
    )
    parser.add_argument(
        "--summary_json",
        default="all_models_summary.json",
        help="Path to save the combined summary JSON.",
    )
    parser.add_argument(
        "--summary_csv",
        default="all_models_summary.csv",
        help="Path to save the combined summary CSV.",
    )
    parser.add_argument(
        "--only", nargs="+", default=None, help="Run only these model names."
    )
    parser.add_argument(
        "--skip", nargs="+", default=None, help="Skip these model names."
    )
    return parser.parse_args()


def run_script(
    script_path: str,
    args: argparse.Namespace,
    trainable: bool,
    enable_train: bool = True,
) -> bool:
    cmd = [
        sys.executable,
        script_path,
        "--csv",
        args.csv,
        "--data_root",
        args.data_root,
        "--annotator",
        args.annotator,
    ]
    if args.max_rows is not None:
        cmd.extend(["--max_rows", str(args.max_rows)])
    if args.max_new_tokens is not None:
        cmd.extend(["--max_new_tokens", str(args.max_new_tokens)])
    if enable_train and args.do_train and trainable:
        cmd.append("--do_train")
        cmd.extend(["--epochs", str(args.epochs), "--batch_size", str(args.batch_size)])
    print(f"\n[MASTER] Running {os.path.basename(script_path)}")
    env = os.environ.copy()
    root_dir = os.path.dirname(os.path.abspath(__file__))
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [root_dir, env.get("PYTHONPATH", "")])
    )
    result = subprocess.run(cmd, cwd=root_dir, env=env)
    if result.returncode != 0:
        print(
            f"[MASTER] ERROR: {os.path.basename(script_path)} exited with {result.returncode}"
        )
        return False
    return True


def load_metrics(metrics_path: str) -> Dict[str, object] | None:
    if not os.path.exists(metrics_path):
        print(f"[MASTER] WARNING: metrics file not found: {metrics_path}")
        return None
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except ValueError as exc:
        print(f"[MASTER] WARNING: failed to parse {metrics_path}: {exc}")
        return None


def print_summary(table: List[Dict[str, object]]) -> None:
    if not table:
        print("[MASTER] No metrics were loaded.")
        return
    headers = ["Model", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "BERTScore-F1"]
    row_format = "{:<18} {:>8} {:>8} {:>8} {:>8} {:>13}"
    print("\n" + "=" * 70)
    print("MASTER SUMMARY")
    print("=" * 70)
    print(row_format.format(*headers))
    print("-" * 70)
    for row in table:
        print(
            row_format.format(
                row["model"],
                format_metric(row.get("rouge1")),
                format_metric(row.get("rouge2")),
                format_metric(row.get("rougeL")),
                format_metric(row.get("bleu")),
                format_metric(row.get("bertscore_f1")),
            )
        )
    print("=" * 70 + "\n")


def format_metric(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def save_summary(table: List[Dict[str, object]], json_path: str, csv_path: str) -> None:
    if not table:
        return
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2)
    print(f"[MASTER] Summary saved to {json_path}")
    headers = [
        "model",
        "rouge1",
        "rouge2",
        "rougeL",
        "bleu",
        "bertscore_precision",
        "bertscore_recall",
        "bertscore_f1",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in table:
            writer.writerow({k: row.get(k) for k in headers})
    print(f"[MASTER] Summary saved to {csv_path}")


def main() -> None:
    args = parse_args()
    selected = []
    model_names = [m["name"] for m in MODEL_SCRIPTS]
    if args.only:
        selected = [name for name in args.only if name in model_names]
    else:
        selected = list(model_names)
    if args.skip:
        selected = [name for name in selected if name not in args.skip]
    if not selected:
        print("[MASTER] No models selected.")
        return
    summary: List[Dict[str, object]] = []
    root_dir = os.path.dirname(os.path.abspath(__file__))
    for entry in MODEL_SCRIPTS:
        if entry["name"] not in selected:
            continue
        if args.do_train and (not entry["trainable"]):
            print(
                f"[MASTER] Skipping training for non-trainable model {entry['name']}."
            )
        script_path = os.path.join(root_dir, entry["script"])
        metrics_path = os.path.join(root_dir, entry["metrics"])
        if not os.path.exists(script_path):
            print(f"[MASTER] ERROR: script not found: {script_path}")
            continue
        if os.path.exists(metrics_path) and (not args.force):
            print(
                f"[MASTER] Skipping {entry['name']} because metrics already exist: {metrics_path}"
            )
        elif not run_script(
            script_path,
            args,
            trainable=entry["trainable"],
            enable_train=entry["trainable"],
        ):
            if args.do_train and entry["trainable"]:
                print(
                    f"[MASTER] Training failed for {entry['name']}; retrying inference-only run."
                )
                if not run_script(
                    script_path, args, trainable=entry["trainable"], enable_train=False
                ):
                    continue
            else:
                continue
        metrics = load_metrics(metrics_path)
        if metrics is None:
            continue
        metrics_payload = metrics.get("metrics") if isinstance(metrics, dict) else None
        if not isinstance(metrics_payload, dict):
            print(f"[MASTER] WARNING: invalid metrics structure in {entry['metrics']}")
            continue
        summary.append(
            {"model": metrics.get("model", entry["name"]), **metrics_payload}
        )
    summary.sort(key=lambda row: row.get("rouge1") or 0.0, reverse=True)
    print_summary(summary)
    save_summary(summary, args.summary_json, args.summary_csv)


if __name__ == "__main__":
    main()
