# lao-lora

Lao has historically been passed down orally, from parents and grandparents to kids, more than through books.
I haven't spoken it in about 15 years, so I'm relearning it with language models, and writing down and digitizing what I find as I go.
This repo is where I test how well models actually know Lao, and it's the starting point for fine-tuning one that knows it better.

Models turn out to know a lot less than they seem to.
On 26 family words, Qwen3-8B picks the right Lao word from four options 80.8% of the time, but when asked to write the word itself it gets 0%, not even ພໍ່ (father).
Family words are where Lao splits what English lumps together: ລຸງ, ອາວ and ນ້າບ່າວ are all "uncle", depending on which parent he's related through and whether he's older or younger than that parent.

## What's here

- `eval_mcq.py` runs BAAI's LaoBench Lao-7k multiple choice questions on a local model with MLX, greedy, one letter answer, unparseable counts as wrong.
- `run_baselines.sh` runs that on six 8 to 12B models (Qwen3, Llama 3.1, Ministral, Gemma 3 and the two SEA-LION models).
- `kin_eval.py` is the family-word test: each word asked as a four option question (once with the answer in each slot) and as "write the Lao word", based on [Recognized but Not Produced](https://arxiv.org/abs/2609.26942).
  The words in `data/kin/words.csv` come from Lao English School class material and their labels are provisional until fluent speakers check them.
- `decontam.py` drops training documents that overlap the eval questions, and `tokstats.py` measures how many tokens each model spends per Lao character.
- `DATA.md` lists the training and eval data, licenses and what decontamination removed.

## Run it

Needs an Apple silicon Mac and [uv](https://docs.astral.sh/uv/).

    uv run python kin_eval.py --model mlx-community/Qwen3-8B-4bit
    ./run_baselines.sh

Results go to `results/`.
The datasets in `data/raw` and `data/clean` aren't committed; `DATA.md` says where each comes from.

The word list and the embedding study it started from live in [lao-data](https://github.com/matthewvilaysack/lao-data) under `lexical-gaps/`.
