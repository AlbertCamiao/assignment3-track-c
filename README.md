# Assignment 3 · Track C

This repository contains the Python implementation for Track C of CSC6052 / CSC5051 / MDS5110 Assignment 3. The target is the frozen Qwen2.5-0.5B-Instruct model on GSM8K. The final configuration and aggregate evaluation results are in [`results/`](results/). The report PDF accompanies the coursework submission.

## Run the dev experiments

Use Python 3.10 or newer. The asset script downloads the frozen model and the official training split from the pinned versions in [`assets/manifest.json`](assets/manifest.json) and verifies each file against its recorded SHA-256 digest. Device selection prefers CUDA, then Apple MPS, then CPU. Use the same runtime throughout a result series.

```sh
python -m pip install -r requirements.txt
python fetch_assets.py
python track_c.py dev --round r0
python track_c.py dev --round r1 --config prompts/r1.json
python track_c_search.py --round r2 --provider deepseek
python track_c_search.py --round r3 --provider deepseek
python track_c_final.py decode
```

The search accepts `DEEPSEEK_API_KEY` or `IMPROVER_API_KEY` through the environment or the root `.env` file. It also accepts `IMPROVER_API_KEY` from Colab Secrets. With a Groq key, use `--provider groq` and set `GROQ_API_KEY`. The proposer sees only visible examples and uses at most 8 calls in R2 or 6 in R3. The target model and scorer run locally.

For a local smoke run use `python track_c.py dev --round r0 --limit 5 --batch-size 5`. Smoke results and full dev results are stored separately. Use `--runs-dir` to begin another experiment series with different settings.

R4 samples at temperature 0.7 from a shortlist of 20 tokens with top-p 0.95. Valid final answer markers vote on the numeric answer. A tie is resolved by the earliest valid sample among the tied answers. With no valid votes, the first sample is scored by the same tutorial parser used in R0–R3. Dev replays the fixed three paths to isolate adaptive stopping and compute its token cost. A frozen adaptive artifact executes stopping directly in the final pass.

## Run the final evaluation

Complete dev experiments first. Freeze records the five evaluated settings and chooses a final artifact by dev accuracy, then mean generations, then mean total tokens.

```sh
python track_c_final.py freeze
python fetch_assets.py --include-test
python track_c_final.py final
python track_c_final.py plot
```

The held-out split is loaded only by the final command. The final plan is fingerprinted, identical frozen artifacts share one result, and a completed final command reuses its saved summary. Reports and plots use the saved dev and test results.

## Regenerate the report data

After the dev and final runs, use `python build_report.py` to generate the tables, case summaries, and figure under `output/latex/` from the saved run records.
