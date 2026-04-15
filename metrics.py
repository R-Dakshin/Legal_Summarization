"""
metrics.py  –  Evaluation: ROUGE, BLEU, BERTScore.

Usage:
    from utils.metrics import evaluate_predictions
    results = evaluate_predictions(predictions, references)
    print_results(results)
"""

from __future__ import annotations
import json
from typing import List, Dict


def evaluate_predictions(
    predictions: List[str],
    references: List[str],
    model_name: str = "bert-base-uncased",
    bertscore_lang: str = "en",
    device: str | None = None,          # None = auto-detect
) -> Dict:
    """
    Compute ROUGE-1/2/L, BLEU, and BERTScore for a list of
    prediction / reference pairs.

    Returns a dict:
    {
      "rouge1": float,  "rouge2": float,  "rougeL": float,
      "bleu":   float,
      "bertscore_precision": float,
      "bertscore_recall":    float,
      "bertscore_f1":        float,
    }
    """
    assert len(predictions) == len(references), \
        "predictions and references must have the same length"

    results: Dict = {}

    # ── ROUGE ────────────────────────────────────────────────────────────────
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        r1s, r2s, rLs = [], [], []
        for pred, ref in zip(predictions, references):
            s = scorer.score(ref, pred)
            r1s.append(s["rouge1"].fmeasure)
            r2s.append(s["rouge2"].fmeasure)
            rLs.append(s["rougeL"].fmeasure)
        results["rouge1"] = round(sum(r1s) / len(r1s), 4)
        results["rouge2"] = round(sum(r2s) / len(r2s), 4)
        results["rougeL"] = round(sum(rLs) / len(rLs), 4)
    except ImportError:
        print("[WARN] rouge_score not installed – skipping ROUGE")
        results.update({"rouge1": None, "rouge2": None, "rougeL": None})

    # ── BLEU ─────────────────────────────────────────────────────────────────
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        import nltk
        nltk.download("punkt_tab", quiet=True)
        smooth = SmoothingFunction().method1
        refs_tok  = [[r.split()] for r in references]
        preds_tok = [p.split() for p in predictions]
        results["bleu"] = round(
            corpus_bleu(refs_tok, preds_tok, smoothing_function=smooth), 4
        )
    except ImportError:
        print("[WARN] nltk not installed – skipping BLEU")
        results["bleu"] = None

    # ── BERTScore ─────────────────────────────────────────────────────────────
    try:
        import bert_score
        import torch

        dev = device
        if dev is None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"

        P, R, F1 = bert_score.score(
            predictions,
            references,
            model_type=model_name,
            lang=bertscore_lang,
            device=dev,
            verbose=False,
        )
        results["bertscore_precision"] = round(P.mean().item(), 4)
        results["bertscore_recall"]    = round(R.mean().item(), 4)
        results["bertscore_f1"]        = round(F1.mean().item(), 4)
    except ImportError:
        print("[WARN] bert_score not installed – skipping BERTScore")
        results.update({
            "bertscore_precision": None,
            "bertscore_recall": None,
            "bertscore_f1": None,
        })  

    return results


def print_results(results: Dict, model_label: str = "Model") -> None:
    """Pretty-print evaluation results."""
    print(f"\n{'='*55}")
    print(f"  Evaluation results for: {model_label}")
    print(f"{'='*55}")
    metrics = [
        ("ROUGE-1",            results.get("rouge1")),
        ("ROUGE-2",            results.get("rouge2")),
        ("ROUGE-L",            results.get("rougeL")),
        ("BLEU",               results.get("bleu")),
        ("BERTScore Precision", results.get("bertscore_precision")),
        ("BERTScore Recall",    results.get("bertscore_recall")),
        ("BERTScore F1",        results.get("bertscore_f1")),
    ]
    for name, val in metrics:
        display = f"{val:.4f}" if isinstance(val, float) else str(val)
        print(f"  {name:<25} {display}")
    print(f"{'='*55}\n")


def save_results(results: Dict, path: str, model_label: str = "Model") -> None:
    """Save results dict + label to a JSON file."""
    payload = {"model": model_label, "metrics": results}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[INFO] Results saved to {path}")
