# Legal Case Note Generation Pipeline

A complete model evaluation pipeline for generating legal case notes from facts and judgments. This repository supports multiple transformer models, automated evaluation with ROUGE / BLEU / BERTScore, and comparison across outputs.

## Project overview

This project processes a dataset of legal cases and generates case note summaries from paired facts and judgements. The code includes model-specific runners, evaluation scripts, and a standardized dataset layout that supports multiple annotators.

## Dataset structure

The dataset uses `clean_data.csv` and the `data/` directory. Columns in the CSV include:
- `Facts_N1`, `Judgement_N1`, `Case_Note_N1`
- `Facts_N2`, `Judgement_N2`, `Case_Note_N2`
- `Facts_N3`, `Judgement_N3`, `Case_Note_N3`
- `Facts_N4`, `Judgement_N4`, `Case_Note_N4`

Each cell stores a file path to the corresponding text file. Set the `DATA_ROOT` environment variable to the repository root so the scripts can resolve these paths correctly.

```powershell
$env:DATA_ROOT = "C:\path\to\project_root"
```

## Installation

1. Create or activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. For gated Hugging Face models, log in:

```bash
huggingface-cli login
```

## Usage

Each model script follows a consistent CLI structure:

```bash
python run_<model>.py \
  --csv clean_data.csv \
  --data_root $DATA_ROOT \
  --annotator N1 \
  --max_rows 100 \
  [--do_train] \
  [--epochs 3] \
  [--batch_size 4]
```

- `--annotator`: choose `N1`, `N2`, `N3`, or `N4`
- `--max_rows`: limit rows for faster testing
- `--do_train`: run fine-tuning before evaluation

## Available scripts

| Script | Model | Type | Fine-tune |
|---|---|---|---|
| `run_phi3.py` | `microsoft/Phi-3-mini-4k-instruct` | Decoder-only | No (zero-shot) |
| `run_gemma.py` | `google/gemma-2b-it` | Decoder-only | No |
| `run_mistral.py` | `mistralai/Mistral-7B-Instruct-v0.3` | Decoder-only | No |
| `run_llama3.py` | `meta-llama/Meta-Llama-3-8B-Instruct` | Decoder-only | No |
| `run_led.py` | `allenai/led-base-16384` | Encoder-decoder | Yes |
| `run_longformer.py` | `allenai/longformer-base-4096` | Encoder-decoder | Yes |
| `run_legalbert.py` | `nlpaueb/legal-bert-base-uncased` | Encoder-decoder | Yes |
| `run_pegasus.py` | `google/pegasus-large` | Encoder-decoder | Yes |
| `run_bart.py` | `facebook/bart-large-cnn` | Encoder-decoder | Yes |
| `run_t5.py` | `t5-base` | Encoder-decoder | Yes |
| `run_bert_finetune.py` | `bert-base-uncased + GPT-2` | Extractive + Generative | Yes |

## Output files

Each model run produces:
- `<model>_predictions.jsonl` — predicted summaries with references
- `<model>_metrics.json` — evaluation metrics such as ROUGE, BLEU, and BERTScore

## Model overrides

You can override default model names using environment variables:

- `PHI3_MODEL`
- `GEMMA_MODEL`
- `MISTRAL_MODEL`
- `LLAMA3_MODEL`
- `LED_MODEL`
- `LONGFORMER_MODEL`
- `LEGALBERT_MODEL`
- `PEGASUS_MODEL`
- `BART_MODEL`
- `T5_MODEL`
- `BERT_MODEL`

## Comparing model results

Use the following snippet to compare all available metric files:

```python
import json
import glob
import pandas as pd

rows = []
for path in sorted(glob.glob("*_metrics.json")):
    with open(path) as f:
        d = json.load(f)
    rows.append({"model": d["model"], **d["metrics"]})

df = pd.DataFrame(rows).sort_values("rouge1", ascending=False)
print(df.to_string(index=False))
```

## Hardware recommendations

| Model family | Minimum VRAM |
|---|---|
| T5-base / BART | 6 GB |
| LED / Longformer | 8 GB |
| PEGASUS-large | 10 GB |
| Phi-3-mini / Gemma-2B | 8 GB |
| Mistral-7B / LLaMA-3-8B | 16 GB |
| Large LLaMA / quantized setups | 2× A100 or 4-bit quantization |

For CPU-only testing, use `--max_rows 10` to reduce runtime.
