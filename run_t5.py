"""
run_t5.py  –  Case-note generation with T5.

T5 treats every NLP task as text-to-text, making it natural for
generation tasks with explicit task prefixes.

Model  : t5-base           (default – fast, ~250M params)
         t5-large          (better quality, ~770M params)
         google/flan-t5-base / google/flan-t5-large  (instruction-tuned)
         Set T5_MODEL env var to override.

Run:
    python run_t5.py --csv clean_data.csv --data_root /path/to/data \
                     --annotator N1 --max_rows 50 \
                     [--do_train --epochs 3 --batch_size 8]

Outputs:
    t5_predictions.jsonl
    t5_metrics.json
    t5_finetuned/  (if --do_train)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_dataset, build_input_text
from utils.metrics import evaluate_predictions, print_results, save_results

MODEL_ID = os.environ.get("T5_MODEL", "t5-base")
MAX_INPUT_LEN  = 512
MAX_OUTPUT_LEN = 256


def run(args):
    print("[INFO] Loading dataset …")
    df = load_dataset(
        csv_path=args.csv,
        annotator=args.annotator,
        data_root=args.data_root,
        max_rows=args.max_rows,
    )
    print(f"[INFO] {len(df)} rows loaded.")

    import torch
    from transformers import (
        T5Tokenizer,
        T5ForConditionalGeneration,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        DataCollatorForSeq2Seq,
    )
    from datasets import Dataset

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[INFO] Loading model {MODEL_ID} …")
    # T5Tokenizer or AutoTokenizer both work; T5Tokenizer is more stable
    try:
        tokenizer = T5Tokenizer.from_pretrained(MODEL_ID, legacy=False)
    except TypeError:
        tokenizer = T5Tokenizer.from_pretrained(MODEL_ID)

    model = T5ForConditionalGeneration.from_pretrained(MODEL_ID)
    model.to(device)

    def make_input(facts, judgment):
        """T5 wants a task prefix."""
        raw = build_input_text(facts, judgment, max_chars=MAX_INPUT_LEN * 4)
        return raw  # already has 'generate case note:' prefix from data_loader

    def tokenise(batch):
        inp = tokenizer(
            batch["input_text"],
            max_length=MAX_INPUT_LEN,
            padding="max_length",
            truncation=True,
        )
        lab = tokenizer(
            batch["target_text"],
            max_length=MAX_OUTPUT_LEN,
            padding="max_length",
            truncation=True,
        )
        # T5 uses -100 for padding in labels so the loss ignores them
        labels = [
            [(lbl if lbl != tokenizer.pad_token_id else -100) for lbl in l]
            for l in lab["input_ids"]
        ]
        inp["labels"] = labels
        return inp

    # ── optional fine-tuning ──────────────────────────────────────────────────
    if args.do_train:
        split = int(len(df) * args.train_split)
        train_df = df.iloc[:split].reset_index(drop=True)
        eval_df  = df.iloc[split:].reset_index(drop=True)

        def make_ds(frame):
            records = [
                {
                    "input_text": make_input(r["facts"], r["judgment"]),
                    "target_text": r["case_note"],
                }
                for r in frame.to_dict("records")
            ]
            return Dataset.from_list(records).map(
                tokenise, batched=True, remove_columns=["input_text", "target_text"]
            )

        train_ds = make_ds(train_df)
        eval_ds  = make_ds(eval_df)
        collator = DataCollatorForSeq2Seq(tokenizer, model=model)

        training_args = Seq2SeqTrainingArguments(
            output_dir=args.checkpoint_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            predict_with_generate=True,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            logging_steps=20,
            fp16=(device == "cuda"),
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            tokenizer=tokenizer,
            data_collator=collator,
        )
        print("[INFO] Starting fine-tuning …")
        trainer.train()
        model.save_pretrained(args.checkpoint_dir)
        tokenizer.save_pretrained(args.checkpoint_dir)
        print(f"[INFO] Saved to {args.checkpoint_dir}")
        inference_df = eval_df
    else:
        inference_df = df

    # ── inference ─────────────────────────────────────────────────────────────
    print(f"[INFO] Running inference on {len(inference_df)} rows …")
    model.eval()
    predictions, references, ids = [], [], []

    for i, row in inference_df.iterrows():
        print(f"  [{i+1}/{len(inference_df)}] {row['id']}", end="\r")
        inp = make_input(row["facts"], row["judgment"])
        enc = tokenizer(
            inp, max_length=MAX_INPUT_LEN, truncation=True, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_length=None,
                max_new_tokens=args.max_new_tokens,
                num_beams=4,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        generated = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        predictions.append(generated)
        references.append(row["case_note"])
        ids.append(row["id"])

    print()

    with open(args.output_jsonl, "w") as f:
        for cid, pred, ref in zip(ids, predictions, references):
            f.write(json.dumps({"id": cid, "prediction": pred, "reference": ref}) + "\n")
    print(f"[INFO] Predictions written to {args.output_jsonl}")

    results = evaluate_predictions(predictions, references)
    label = f"T5 ({MODEL_ID})" + (" fine-tuned" if args.do_train else "")
    print_results(results, model_label=label)
    save_results(results, args.output_metrics, model_label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case-note generation with T5")
    parser.add_argument("--csv",            default="clean_data.csv")
    parser.add_argument("--data_root",      default=os.environ.get("DATA_ROOT", "."))
    parser.add_argument("--annotator",      default="N1", choices=["N1","N2","N3","N4"])
    parser.add_argument("--max_rows",       type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--do_train",       action="store_true")
    parser.add_argument("--train_split",    type=float, default=0.8)
    parser.add_argument("--epochs",         type=int, default=3)
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--checkpoint_dir", default="t5_finetuned")
    parser.add_argument("--output_jsonl",   default="t5_predictions.jsonl")
    parser.add_argument("--output_metrics", default="t5_metrics.json")
    args = parser.parse_args()
    run(args)
