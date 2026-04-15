"""
run_bert_finetune.py  –  Case-note generation with fine-tuned BERT.

BERT is encoder-only so we use it in two ways here:
  1. Extractive step: score each sentence's importance using BERT embeddings
     and select the top-k sentences.
  2. Abstractive head: an attached GPT-2 decoder is fine-tuned to turn the
     extracted sentences into fluent case notes (EncoderDecoderModel).

Model  : bert-base-uncased        (default)
         bert-large-uncased
         Set BERT_MODEL env var to override.

Run:
    python run_bert_finetune.py --csv clean_data.csv --data_root /path/to/data \
                                 --annotator N1 --max_rows 50 --do_train \
                                 --epochs 3 --batch_size 8

Outputs:
    bert_predictions.jsonl
    bert_metrics.json
    bert_finetuned/  (if --do_train)
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_dataset, build_input_text
from utils.metrics import evaluate_predictions, print_results, save_results

MODEL_ID      = os.environ.get("BERT_MODEL", "bert-base-uncased")
DECODER_MODEL = "gpt2"
MAX_INPUT_LEN  = 512
MAX_OUTPUT_LEN = 256
TOP_K_SENTS    = 8   # sentences to keep in extractive step


# ── extractive step ───────────────────────────────────────────────────────────
def split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15]


def extract_top_sentences(text: str, tokenizer, model, device, top_k=TOP_K_SENTS):
    """Score sentences by [CLS] norm, return top-k joined."""
    import torch

    sentences = split_sentences(text)
    if not sentences:
        return text[:1000]
    if len(sentences) <= top_k:
        return " ".join(sentences)

    scores = []
    for sent in sentences:
        enc = tokenizer(
            sent, max_length=MAX_INPUT_LEN, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            out = model(**enc)
        cls_vec = out.last_hidden_state[:, 0, :]
        scores.append(cls_vec.norm().item())

    ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    selected = sorted(ranked[:top_k])   # keep original order
    return " ".join(sentences[i] for i in selected)


# ── model builder ─────────────────────────────────────────────────────────────
def build_model():
    from transformers import EncoderDecoderModel, AutoTokenizer

    model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        MODEL_ID, DECODER_MODEL
    )
    enc_tok = AutoTokenizer.from_pretrained(MODEL_ID)
    dec_tok = AutoTokenizer.from_pretrained(DECODER_MODEL)

    if dec_tok.pad_token is None:
        dec_tok.add_special_tokens({"pad_token": "[PAD]"})
        model.decoder.resize_token_embeddings(len(dec_tok))

    model.config.decoder_start_token_id = dec_tok.bos_token_id
    model.config.eos_token_id           = dec_tok.eos_token_id
    model.config.pad_token_id           = dec_tok.pad_token_id

    return model, enc_tok, dec_tok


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
    from transformers import AutoModel, AutoTokenizer as AT
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # encoder used for scoring sentences
    print(f"[INFO] Loading BERT encoder for sentence scoring …")
    score_tok   = AT.from_pretrained(MODEL_ID)
    score_model = AutoModel.from_pretrained(MODEL_ID).to(device)
    score_model.eval()

    # extractive pass over all rows
    print("[INFO] Extracting top sentences …")
    df["extracted"] = df.apply(
        lambda row: extract_top_sentences(
            row["facts"] + " " + row["judgment"],
            score_tok, score_model, device
        ),
        axis=1,
    )

    # release scoring model before loading gen model
    del score_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[INFO] Building BERT + GPT2 generation model …")
    model, enc_tok, dec_tok = build_model()
    model.to(device)

    # ── optional fine-tuning ──────────────────────────────────────────────────
    if args.do_train:
        from torch.utils.data import DataLoader, Dataset as TorchDataset
        from torch.optim import AdamW
        from tqdm import tqdm

        split = int(len(df) * args.train_split)
        train_df = df.iloc[:split].reset_index(drop=True)
        eval_df  = df.iloc[split:].reset_index(drop=True)

        class CaseDS(TorchDataset):
            def __init__(self, frame):
                self.rows = frame.to_dict("records")

            def __len__(self): return len(self.rows)

            def __getitem__(self, idx):
                row = self.rows[idx]
                enc = enc_tok(
                    row["extracted"],
                    max_length=MAX_INPUT_LEN,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                with dec_tok.as_target_tokenizer():
                    lab = dec_tok(
                        row["case_note"],
                        max_length=MAX_OUTPUT_LEN,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    )
                return {
                    "input_ids":      enc["input_ids"].squeeze(0),
                    "attention_mask": enc["attention_mask"].squeeze(0),
                    "labels":         lab["input_ids"].squeeze(0),
                }

        loader = DataLoader(CaseDS(train_df), batch_size=args.batch_size, shuffle=True)
        opt = AdamW(model.parameters(), lr=2e-5)
        model.train()

        for ep in range(args.epochs):
            total = 0.0
            for batch in tqdm(loader, desc=f"Epoch {ep+1}"):
                batch = {k: v.to(device) for k, v in batch.items()}
                loss = model(**batch).loss
                loss.backward()
                opt.step()
                opt.zero_grad()
                total += loss.item()
            print(f"  Epoch {ep+1} avg loss: {total/len(loader):.4f}")

        model.save_pretrained(args.checkpoint_dir)
        enc_tok.save_pretrained(args.checkpoint_dir + "/enc_tok")
        dec_tok.save_pretrained(args.checkpoint_dir + "/dec_tok")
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
        enc = enc_tok(
            row["extracted"],
            max_length=MAX_INPUT_LEN,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            out_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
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
    label = f"BERT ({MODEL_ID}) + GPT2" + (" fine-tuned" if args.do_train else "")
    print_results(results, model_label=label)
    save_results(results, args.output_metrics, model_label=label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case-note generation with BERT fine-tune")
    parser.add_argument("--csv",            default="clean_data.csv")
    parser.add_argument("--data_root",      default=os.environ.get("DATA_ROOT", "."))
    parser.add_argument("--annotator",      default="N1", choices=["N1","N2","N3","N4"])
    parser.add_argument("--max_rows",       type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--do_train",       action="store_true")
    parser.add_argument("--train_split",    type=float, default=0.8)
    parser.add_argument("--epochs",         type=int, default=3)
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--checkpoint_dir", default="bert_finetuned")
    parser.add_argument("--output_jsonl",   default="bert_predictions.jsonl")
    parser.add_argument("--output_metrics", default="bert_metrics.json")
    args = parser.parse_args()
    run(args)
