"""
run_led.py  –  Case-note generation with LED (Longformer Encoder-Decoder).

LED is purpose-built for long-document summarisation and is ideal for
legal texts that can exceed standard 512-token limits.

Model  : allenai/led-base-16384  (default)
         allenai/led-large-16384 (better quality, more VRAM)
         Set LED_MODEL env var to override.

Run (inference only):
    python run_led.py --csv clean_data.csv --data_root /path/to/data \
                      --annotator N1 --max_rows 50

Run (fine-tune then evaluate):
    python run_led.py --csv clean_data.csv --data_root /path/to/data \
                      --annotator N1 --do_train --train_split 0.8 \
                      --epochs 3 --batch_size 2

Outputs:
    led_predictions.jsonl
    led_metrics.json
    led_finetuned/  (if --do_train)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_dataset, build_input_text
from utils.metrics import evaluate_predictions, print_results, save_results

MODEL_ID = os.environ.get("LED_MODEL", "allenai/led-base-16384")

MAX_INPUT_LEN  = 4096   # tokens; LED can handle up to 16k
MAX_OUTPUT_LEN = 512


def make_hf_dataset(df, tokenizer, max_input=MAX_INPUT_LEN, max_output=MAX_OUTPUT_LEN):
    """Convert DataFrame to HuggingFace Dataset with tokenised tensors."""
    from datasets import Dataset

    records = []
    for _, row in df.iterrows():
        inp = build_input_text(row["facts"], row["judgment"], max_chars=max_input * 4)
        records.append({"input_text": inp, "target_text": row["case_note"]})

    raw = Dataset.from_list(records)

    def tokenise(batch):
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=max_input,
            padding="max_length",
            truncation=True,
        )
        labels = tokenizer(
            batch["target_text"],
            max_length=max_output,
            padding="max_length",
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        # global attention on first token (LED requirement)
        model_inputs["global_attention_mask"] = [
            [1] + [0] * (max_input - 1) for _ in batch["input_text"]
        ]
        return model_inputs

    return raw.map(tokenise, batched=True, remove_columns=["input_text", "target_text"])


def run(args):
    print(f"[INFO] Loading dataset …")
    df = load_dataset(
        csv_path=args.csv,
        annotator=args.annotator,
        data_root=args.data_root,
        max_rows=args.max_rows,
    )
    print(f"[INFO] {len(df)} rows loaded.")

    import torch
    from transformers import (
        AutoTokenizer,
        LEDForConditionalGeneration,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        DataCollatorForSeq2Seq,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[INFO] Loading tokeniser and model {MODEL_ID} …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = LEDForConditionalGeneration.from_pretrained(MODEL_ID)
    model.to(device)

    # ── optional fine-tuning ──────────────────────────────────────────────────
    if args.do_train:
        split_idx = int(len(df) * args.train_split)
        train_df  = df.iloc[:split_idx].reset_index(drop=True)
        eval_df   = df.iloc[split_idx:].reset_index(drop=True)

        print(f"[INFO] Tokenising {len(train_df)} train / {len(eval_df)} eval rows …")
        train_ds = make_hf_dataset(train_df, tokenizer)
        eval_ds  = make_hf_dataset(eval_df, tokenizer)

        collator = DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=64)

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
            gradient_accumulation_steps=4,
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
        print(f"[INFO] Model saved to {args.checkpoint_dir}")

        # use eval split for final metrics
        inference_df = eval_df
    else:
        inference_df = df

    # ── inference ─────────────────────────────────────────────────────────────
    print(f"[INFO] Running inference on {len(inference_df)} rows …")
    model.eval()
    predictions, references, ids = [], [], []

    for i, row in inference_df.iterrows():
        print(f"  [{i+1}/{len(inference_df)}] {row['id']}", end="\r")
        inp = build_input_text(row["facts"], row["judgment"], max_chars=MAX_INPUT_LEN * 4)
        enc = tokenizer(
            inp,
            max_length=MAX_INPUT_LEN,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        global_attn = torch.zeros_like(enc["input_ids"])
        global_attn[:, 0] = 1
        enc["global_attention_mask"] = global_attn

        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_length=None,
                max_new_tokens=args.max_new_tokens,
                num_beams=4,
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
    label = f"LED ({MODEL_ID})" + (" fine-tuned" if args.do_train else "")
    print_results(results, model_label=label)
    save_results(results, args.output_metrics, model_label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case-note generation with LED")
    parser.add_argument("--csv",            default="clean_data.csv")
    parser.add_argument("--data_root",      default=os.environ.get("DATA_ROOT", "."))
    parser.add_argument("--annotator",      default="N1", choices=["N1","N2","N3","N4"])
    parser.add_argument("--max_rows",       type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--do_train",       action="store_true")
    parser.add_argument("--train_split",    type=float, default=0.8)
    parser.add_argument("--epochs",         type=int, default=3)
    parser.add_argument("--batch_size",     type=int, default=2)
    parser.add_argument("--checkpoint_dir", default="led_finetuned")
    parser.add_argument("--output_jsonl",   default="led_predictions.jsonl")
    parser.add_argument("--output_metrics", default="led_metrics.json")
    args = parser.parse_args()
    run(args)
