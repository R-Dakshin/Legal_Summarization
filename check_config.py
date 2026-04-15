
from transformers import AutoConfig
import os

MODEL_ID = os.environ.get("PHI3_MODEL", "microsoft/Phi-3-mini-4k-instruct")
try:
    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    print(f"rope_scaling: {config.rope_scaling}")
except Exception as e:
    print(f"Error: {e}")
