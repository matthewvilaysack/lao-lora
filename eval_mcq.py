"""Zero-shot LaoBench Lao-7k multiple-choice eval with MLX, following the paper's protocol:
greedy decoding, model must output one option letter, unparseable answers count as wrong."""

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

LETTERS = "ABCD"
INSTRUCTION = (
    "Answer the following multiple-choice question written in Lao. "
    "Reply with only the letter of the correct option (A, B, C, or D)."
)


def load_items(path: Path, subset: int | None, seed: int) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df[df["A"].notna()].copy()
    df["answer"] = df["answer"].str.strip().str.upper()
    df = df[df["answer"].isin(list(LETTERS))]
    if subset:
        frac = subset / len(df)
        df = df.groupby("data_type", group_keys=False).sample(frac=frac, random_state=seed)
    return df.reset_index(drop=True)


def build_prompt(tokenizer, row) -> str:
    options = "\n".join(f"{l}. {row[l]}" for l in LETTERS)
    user = f"{INSTRUCTION}\n\n{row['question']}\n\n{options}\n\nAnswer:"
    messages = [{"role": "user", "content": user}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def extract(text: str) -> str | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    found = set(re.findall(r"\b([ABCD])\b", text.upper()))
    return found.pop() if len(found) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--subset", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/raw/lao7k.parquet")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    items = load_items(Path(args.data), args.subset or None, args.seed)
    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=0.0)

    rows = []
    start = time.time()
    for i, row in items.iterrows():
        output = generate(model, tokenizer, build_prompt(tokenizer, row), max_tokens=16, sampler=sampler)
        pred = extract(output)
        rows.append({"data_type": row["data_type"], "gold": row["answer"], "pred": pred, "raw": output})
        if i % 50 == 0:
            print(f"{i}/{len(items)} {time.time() - start:.0f}s", flush=True)

    res = pd.DataFrame(rows)
    res["correct"] = res["pred"] == res["gold"]
    summary = {
        "model": args.model,
        "n": len(res),
        "subset_seed": args.seed,
        "accuracy": round(res["correct"].mean() * 100, 2),
        "by_type": (res.groupby("data_type")["correct"].mean() * 100).round(2).to_dict(),
        "unparsed_pct": round(res["pred"].isna().mean() * 100, 2),
        "pred_dist": res["pred"].value_counts(dropna=False).to_dict(),
        "seconds": round(time.time() - start),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.model.replace("/", "__") + f"__n{len(res)}"
    res.to_json(out / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
    (out / f"{name}.summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
