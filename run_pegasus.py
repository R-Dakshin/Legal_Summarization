"""
run_pegasus.py  –  Case-note generation with PEGASUS.

PEGASUS is Google's summarisation model pre-trained with gap-sentence
generation — highly effective for legal document summarisation.

Model  : google/pegasus-large         (default – general domain)
         nsi319/legal-pegasus         (legal domain, recommended)
         google/pegasus-xsum          (news summarisation, good baseline)
         Set PEGASUS_MODEL env var to override.

Run:
    python run_pegasus.py --csv clean_data.csv --data_root /path/to/data \
                          --annotator N1 --max_rows 50 \
                          [--do_train --epochs 3 --batch_size 2]

Outputs:
    pegasus_predictions.jsonl
    pegasus_metrics.json
    pegasus_finetuned/  (if --do_train)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_dataset, build_input_text
from utils.metrics import evaluate_predictions, print_results, save_results

MODEL_ID = os.environ.get("PEGASUS_MODEL", "google/pegasus-large")
MAX_INPUT_LEN  = 1024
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
        PegasusTokenizer,
        PegasusForConditionalGeneration,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        DataCollatorForSeq2Seq,
    )
    from datasets import Dataset

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[INFO] Loading model {MODEL_ID} …")
    tokenizer = PegasusTokenizer.from_pretrained(MODEL_ID)
    model = PegasusForConditionalGeneration.from_pretrained(MODEL_ID)
    model.to(device)

    def tokenise(batch):
        inp = tokenizer(
            batch["input_text"],
            max_length=MAX_INPUT_LEN,
            padding="max_length",
            truncation=True,
        )
        with tokenizer.as_target_tokenizer():
            lab = tokenizer(
                batch["target_text"],
                max_length=MAX_OUTPUT_LEN,
                padding="max_length",
                truncation=True,
            )
        inp["labels"] = lab["input_ids"]
        return inp

    # ── optional fine-tuning ──────────────────────────────────────────────────
    if args.do_train:
        split = int(len(df) * args.train_split)
        train_df = df.iloc[:split].reset_index(drop=True)
        eval_df  = df.iloc[split:].reset_index(drop=True)

        def make_ds(frame):
            records = [
                {
                    "input_text": build_input_text(r["facts"], r["judgment"],
                                                    max_chars=MAX_INPUT_LEN * 4),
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
        inp = build_input_text(row["facts"], row["judgment"],
                                max_chars=MAX_INPUT_LEN * 4)
        enc = tokenizer(
            inp, max_length=MAX_INPUT_LEN, truncation=True, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_length=None,
                max_new_tokens=args.max_new_tokens,
                num_beams=4,
                length_penalty=2.0,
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
    label = f"PEGASUS ({MODEL_ID})" + (" fine-tuned" if args.do_train else "")
    print_results(results, model_label=label)
    save_results(results, args.output_metrics, model_label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case-note generation with PEGASUS")
    parser.add_argument("--csv",            default="clean_data.csv")
    parser.add_argument("--data_root",      default=os.environ.get("DATA_ROOT", "."))
    parser.add_argument("--annotator",      default="N1", choices=["N1","N2","N3","N4"])
    parser.add_argument("--max_rows",       type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--do_train",       action="store_true")
    parser.add_argument("--train_split",    type=float, default=0.8)
    parser.add_argument("--epochs",         type=int, default=3)
    parser.add_argument("--batch_size",     type=int, default=2)
    parser.add_argument("--checkpoint_dir", default="pegasus_finetuned")
    parser.add_argument("--output_jsonl",   default="pegasus_predictions.jsonl")
    parser.add_argument("--output_metrics", default="pegasus_metrics.json")
    args = parser.parse_args()
    run(args)
