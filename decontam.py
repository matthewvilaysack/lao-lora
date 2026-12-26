"""Drop training documents that share a long character span with any LaoBench Lao-7k item.

Lao has no word spaces, so overlap is measured on normalized character shingles. Benchmark
shingles are indexed at stride 1 and corpus windows probed at stride STRIDE, which catches any
shared span of at least SHINGLE + STRIDE - 1 characters."""

import json
import re
import sys
from pathlib import Path

import pandas as pd

SHINGLE = 40
STRIDE = 20
LAO = re.compile(r"[຀-໿]")


def norm(s: str) -> str:
    return re.sub(r"[\s​‌‍\.,!?\"'()\[\]:;\-–—]", "", str(s))


def bench_shingles(path: Path) -> set[str]:
    df = pd.read_parquet(path)
    texts = pd.concat([df[c] for c in ["question", "answer", "A", "B", "C", "D", "explanation"]]).dropna()
    grams = set()
    for t in texts:
        t = norm(t)
        if len(LAO.findall(t)) < SHINGLE // 2:
            continue
        grams.update(t[i : i + SHINGLE] for i in range(len(t) - SHINGLE + 1))
    return grams


def contaminated(text: str, grams: set[str]) -> bool:
    t = norm(text)
    return any(t[i : i + SHINGLE] in grams for i in range(0, max(len(t) - SHINGLE + 1, 1), STRIDE))


def main(src: str, text_cols: list[str], out: str):
    grams = bench_shingles(Path("data/raw/lao7k.parquet"))
    df = pd.read_parquet(src)
    text = df[text_cols].astype(str).agg("\n".join, axis=1)
    mask = text.map(lambda t: contaminated(t, grams))
    df[~mask].to_parquet(out)
    report = {"source": src, "docs": len(df), "dropped": int(mask.sum()), "kept": int((~mask).sum()),
              "chars_kept": int(text[~mask].str.len().sum()), "shingle": SHINGLE, "stride": STRIDE,
              "bench_shingles": len(grams)}
    print(json.dumps(report, indent=2))
    Path(out).with_suffix(".decontam.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3])
