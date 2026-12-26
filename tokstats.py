"""Tokens per Lao character for each candidate tokenizer, measured on LaoBench Lao text."""
import json
import pandas as pd
from transformers import AutoTokenizer

MODELS = [
    "mlx-community/Ministral-8B-Instruct-2410-4bit",
    "mlx-community/Qwen3-8B-4bit",
    "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
    "mlx-community/Llama-SEA-LION-v3-8B-IT-mlx-4bit",
    "mlx-community/Gemma-SEA-LION-v3-9B-IT-mlx-4bit",
    "mlx-community/gemma-3-12b-it-4bit",
]

df = pd.read_parquet("data/raw/lao7k.parquet")
lao = df[df["A"].notna()][["question", "A", "B", "C", "D"]].astype(str).agg(" ".join, axis=1)
text = "\n".join(lao.head(2000)).replace("​", "")
chars = len(text)
out = {}
for m in MODELS:
    tok = AutoTokenizer.from_pretrained(m)
    n = len(tok.encode(text, add_special_tokens=False))
    out[m] = round(n / chars, 3)
    print(f"{m:55s} {out[m]} tokens/char")
json.dump({"chars": chars, "tokens_per_char": out}, open("results/tokstats.json", "w"), indent=2)
