#!/bin/zsh
set -u
cd "$(dirname "$0")"
run() { uv run python eval_mcq.py --model "$1" --subset 500 --out "results/$2" 2>&1 | grep -v Fetching > "logs/$(echo $1 | tr / _)__$2.log"; }
mkdir -p logs
run mlx-community/Ministral-8B-Instruct-2410-bf16 repro
run mlx-community/Ministral-8B-Instruct-2410-4bit screen
run mlx-community/Qwen3-8B-4bit screen
run mlx-community/Qwen3-8B-4bit repeat
run mlx-community/Meta-Llama-3.1-8B-Instruct-4bit screen
run mlx-community/Llama-SEA-LION-v3-8B-IT-mlx-4bit screen
run mlx-community/Gemma-SEA-LION-v3-9B-IT-mlx-4bit screen
run mlx-community/gemma-3-12b-it-4bit screen
echo ALL_DONE
