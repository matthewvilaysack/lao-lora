"""Lao family-word test: can a model pick the right kinship term, and can it produce it?

Each family word is asked two ways, following "Recognized but Not Produced" (2026):
  mcq  pick the Lao word for an English description from four options,
       once with the answer in each position, so position bias cancels out
  gen  write the Lao word for the description, scored by exact match after normalization

Labels in data/kin/words.csv are provisional until fluent speakers check them."""

import argparse
import json
import random
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from eval_mcq import LETTERS, extract

MCQ_INSTRUCTION = (
    "Which Lao word means the family member described below? "
    "Reply with only the letter of the correct option (A, B, C, or D)."
)
GEN_INSTRUCTION = "Reply with only the Lao word, written in Lao script, and nothing else."
LAO_RUN = re.compile(r"[຀-໿]+")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("​", "").strip()


def load_items(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["domain"] == "kinship"].copy()
    df["meaning"] = df["target_en"].fillna(df["gloss_en"])
    accepted = df.groupby("gloss_en")["lao"].apply(lambda s: sorted(normalize(w) for w in s))
    df["accepted"] = df["gloss_en"].map(accepted)
    return df.reset_index(drop=True)


def mcq_prompts(items: pd.DataFrame, seed: int) -> list[dict]:
    rng = random.Random(seed)
    prompts = []
    for _, row in items.iterrows():
        others = items[items["gloss_en"] != row["gloss_en"]]["lao"].tolist()
        distractors = rng.sample(others, 3)
        for gold in range(4):
            options = distractors[:gold] + [row["lao"]] + distractors[gold:]
            listed = "\n".join(f"{l}. {w}" for l, w in zip(LETTERS, options))
            user = f"{MCQ_INSTRUCTION}\n\nFamily member: {row['meaning']}\n\n{listed}\n\nAnswer:"
            prompts.append({"task": "mcq", "lao": row["lao"], "label": row["label"], "gold": LETTERS[gold], "user": user})
    return prompts


def gen_prompts(items: pd.DataFrame) -> list[dict]:
    return [
        {
            "task": "gen",
            "lao": row["lao"],
            "label": row["label"],
            "gold": row["accepted"],
            "user": f"What is the Lao word for this family member: {row['meaning']}?\n\n{GEN_INSTRUCTION}",
        }
        for _, row in items.iterrows()
    ]


def chat(tokenizer, user: str) -> str:
    messages = [{"role": "user", "content": user}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def score(prompt: dict, output: str) -> dict:
    if prompt["task"] == "mcq":
        pred = extract(output)
        return {"pred": pred, "correct": pred == prompt["gold"], "contains": pred == prompt["gold"]}
    text = normalize(re.sub(r"<think>.*?</think>", "", output, flags=re.S))
    # Lao puts no spaces inside words, so "ລູກ ຊາຍ" is one answer split by the model.
    text = re.sub(r"(?<=[຀-໿])\s+(?=[຀-໿])", "", text)
    runs = LAO_RUN.findall(text)
    pred = runs[0] if runs else None
    return {
        "pred": pred,
        "correct": pred in prompt["gold"],
        "contains": any(word in text for word in prompt["gold"]),
    }


def summarize(res: pd.DataFrame, model: str, seconds: float) -> dict:
    def pct(s):
        return round(s.mean() * 100, 1)

    out = {"model": model, "words": int(res["lao"].nunique()), "seconds": round(seconds)}
    for task, group in res.groupby("task"):
        out[task] = {
            "accuracy": pct(group["correct"]),
            "by_label": group.groupby("label")["correct"].apply(pct).to_dict(),
            "no_answer_pct": pct(group["pred"].isna()),
        }
    out["gen"]["contains_accuracy"] = pct(res[res["task"] == "gen"]["contains"])
    out["recognize_minus_produce"] = round(out["mcq"]["accuracy"] - out["gen"]["accuracy"], 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--words", default="data/kin/words.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/kin")
    args = ap.parse_args()

    items = load_items(Path(args.words))
    prompts = mcq_prompts(items, args.seed) + gen_prompts(items)
    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=0.0)

    rows = []
    start = time.time()
    for p in prompts:
        max_tokens = 16 if p["task"] == "mcq" else 32
        output = generate(model, tokenizer, chat(tokenizer, p["user"]), max_tokens=max_tokens, sampler=sampler)
        rows.append({k: p[k] for k in ("task", "lao", "label", "gold")} | score(p, output) | {"raw": output})

    res = pd.DataFrame(rows)
    summary = summarize(res, args.model, time.time() - start)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.model.replace("/", "__")
    res.to_json(out / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    (out / f"{name}.summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
