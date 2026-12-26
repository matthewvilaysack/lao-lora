# Data inventory

| Source | Use | Docs kept | Lao chars kept | License | Dropped by decontamination |
|---|---|---|---|---|---|
| laonlp/weblao-corpus | continued pretraining | 116,180 of 116,885 | 183.0M | ODC-BY | 705 |
| saillab/alpaca-lao-cleaned (train) | instruction tuning | 41,599 of 41,601 | 29.4M | CC BY-NC, research only | 2 |
| BAAI/LaoBench Lao-7k | evaluation only, never trained on | 7,000 | n/a | Apache-2.0 | n/a |

Decontamination drops any training document sharing a normalized character span of 59+ characters with a Lao-7k question, option, answer, or explanation (`decontam.py`, 40-char shingles probed at stride 20).
Spot checks show some drops are stock phrases such as the country's official name rather than leaked items, so the filter over-drops slightly; that is the safe direction.

The Alpaca set was machine-translated with Google Translate and is noisy (code keywords translated into Lao).
Its NC license means it stays out of anything commercial, including Vao.

FLORES-200 Lao (`openlanguagedata/flores_plus`, `lao_Laoo`) is planned as a held-out translation test but is gated; its terms have not been accepted.

Token cost depends heavily on the base model (see `results/tokstats.json`): 0.61 tokens per Lao char on Gemma-3 versus 1.89 on Llama-3.1, so the 183M-char web corpus is roughly 110M tokens on Gemma-3 and 350M on Llama.
