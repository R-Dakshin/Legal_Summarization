"""
run_longformer.py  –  Case-note generation with Longformer.

Strategy: use Longformer's global-attention encoder to identify the most
relevant sentences (extractive step), then pass the summary to a seq2seq
head for abstractive generation.

Here we use  allenai/longformer-base-4096  as the backbone and attach a
simple generative wrapper.  For best results use --do_train to fine-tune.

Model  : allenai/longformer-base-4096  (default)
         allenai/longformer-large-4096
         Set LONGFORMER_MODEL env var.

Run:
    python run_longformer.py --csv clean_data.csv --data_root /path/to/data \
                              --annotator N1 --max_rows 50 \
                              [--do_train --epochs 3 --batch_size 2]

Outputs:
    longformer_predictions.jsonl
    longformer_metrics.json
    longformer_finetuned/  (if --do_train)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_dataset, build_input_text
from utils.metrics import evaluate_predictions, print_results, save_results

MODEL_ID = os.environ.get("LONGFORMER_MODEL", "allenai/longformer-base-4096")

# We wrap Longformer as an Encoder-Decoder using EncoderDecoderModel.
# The decoder is a fresh GPT-2 small; fine-tuning is strongly recommended.
DECODER_MODEL = "gpt2"

MAX_INPUT_LEN  = 2048
MAX_OUTPUT_LEN = 256


def build_encoder_decoder(encoder_name, decoder_name):
    """Build an EncoderDecoderModel from a Longformer encoder + GPT-2 decoder."""
    from transformers import (
        LongformerModel,
        AutoTokenizer,
        EncoderDecoderModel,
        GPT2Config,
    )

    model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        encoder_name, decoder_name
    )
    enc_tok = AutoTokenizer.from_pretrained(encoder_name)
    dec_tok = AutoTokenizer.from_pretrained(decoder_name)

    if dec_tok.pad_token is None:
        dec_tok.add_special_tokens({"pad_token": "[PAD]"})
        model.decoder.resize_token_embeddings(len(dec_tok))

    # configure cross-attention
    model.config.decoder_start_token_id = dec_tok.bos_token_id
    model.config.eos_token_id           = dec_tok.eos_token_id
    model.config.pad_token_id           = dec_tok.pad_token_id

    return model, enc_tok, dec_tok


def tokenise_batch(batch, enc_tok, dec_tok):
    inputs = enc_tok(
        batch["input_text"],
        max_length=MAX_INPUT_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    # global attention on first token for Longformer
    inputs["global_attention_mask"] = inputs["attention_mask"].clone()
    inputs["global_attention_mask"][:, 1:] = 0

    with dec_tok.as_target_tokenizer():
        labels = dec_tok(
            batch["target_text"],
            max_length=MAX_OUTPUT_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
    inputs["labels"] = labels["input_ids"]
    return inputs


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
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[INFO] Building Longformer+GPT2 model …")
    model, enc_tok, dec_tok = build_encoder_decoder(MODEL_ID, DECODER_MODEL)
    model.to(device)

    # ── optional fine-tuning ──────────────────────────────────────────────────
    if args.do_train:
        from torch.utils.data import DataLoader, Dataset as TorchDataset
        from torch.optim import AdamW
        from tqdm import tqdm

        split = int(len(df) * args.train_split)
        train_df = df.iloc[:split].reset_index(drop=True)
        eval_df  = df.iloc[split:].reset_index(drop=True)

        class CaseDataset(TorchDataset):
            def __init__(self, frame):
                self.rows = frame.to_dict("records")

            def __len__(self): return len(self.rows)

            def __getitem__(self, idx):
                row = self.rows[idx]
                inp = build_input_text(row["facts"], row["judgment"],
                                       max_chars=MAX_INPUT_LEN * 3)
                batch = tokenise_batch(
                    {"input_text": [inp], "target_text": [row["case_note"]]},
                    enc_tok, dec_tok,
                )
                return {k: v.squeeze(0) for k, v in batch.items()}

        loader = DataLoader(CaseDataset(train_df), batch_size=args.batch_size,
                             shuffle=True)
        opt = AdamW(model.parameters(), lr=2e-5)
        model.train()

        for ep in range(args.epochs):
            total_loss = 0.0
            for step, batch in enumerate(tqdm(loader, desc=f"Epoch {ep+1}")):
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                loss.backward()
                opt.step()
                opt.zero_grad()
                total_loss += loss.item()
            print(f"  Epoch {ep+1} avg loss: {total_loss/len(loader):.4f}")

        model.save_pretrained(args.checkpoint_dir)
        enc_tok.save_pretrained(args.checkpoint_dir + "/enc_tok")
        dec_tok.save_pretrained(args.checkpoint_dir + "/dec_tok")
        print(f"[INFO] Model saved to {args.checkpoint_dir}")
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
                                max_chars=MAX_INPUT_LEN * 3)
        enc = enc_tok(
            inp, max_length=MAX_INPUT_LEN, truncation=True, return_tensors="pt"
        ).to(device)

        global_attn = enc["attention_mask"].clone()
        global_attn[:, 1:] = 0
        enc["global_attention_mask"] = global_attn

        with torch.no_grad():
            out_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                global_attention_mask=enc["global_attention_mask"],
                max_length=None,
                max_new_tokens=args.max_new_tokens,
                num_beams=4,
                early_stopping=True,
            )
        generated = dec_tok.decode(out_ids[0], skip_special_tokens=True).strip()
        predictions.append(generated)
        references.append(row["case_note"])
        ids.append(row["id"])

    print()

    with open(args.output_jsonl, "w") as f:
        for cid, pred, ref in zip(ids, predictions, references):
            f.write(json.dumps({"id": cid, "prediction": pred, "reference": ref}) + "\n")
    print(f"[INFO] Predictions written to {args.output_jsonl}")

    results = evaluate_predictions(predictions, references)
    label = f"Longformer ({MODEL_ID})" + (" fine-tuned" if args.do_train else "")
    print_results(results, model_label=label)
    save_results(results, args.output_metrics, model_label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case-note generation with Longformer")
    parser.add_argument("--csv",            default="clean_data.csv")
    parser.add_argument("--data_root",      default=os.environ.get("DATA_ROOT", "."))
    parser.add_argument("--annotator",      default="N1", choices=["N1","N2","N3","N4"])
    parser.add_argument("--max_rows",       type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--do_train",       action="store_true")
    parser.add_argument("--train_split",    type=float, default=0.8)
    parser.add_argument("--epochs",         type=int, default=3)
    parser.add_argument("--batch_size",     type=int, default=2)
    parser.add_argument("--checkpoint_dir", default="longformer_finetuned")
    parser.add_argument("--output_jsonl",   default="longformer_predictions.jsonl")
    parser.add_argument("--output_metrics", default="longformer_metrics.json")
    args = parser.parse_args()
    run(args)
