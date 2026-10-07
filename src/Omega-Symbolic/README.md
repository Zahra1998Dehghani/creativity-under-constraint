# Omega-Symbolic

Numeric variants of [OMEGA](https://huggingface.co/datasets/allenai/omega-explorative)
problems, the OMEGA-Constraint benchmark, and their scoring.

## Files

| File | Purpose |
|---|---|
| `make_omega_bench.py` | variants, constraint conditions, solvers and verifiers |
| `regen_variants_matched.py` | variants matched to the original's arithmetic difficulty |
| `make_omega_ids.py` | the sampled problem ids |
| `variant_profile.py` | difficulty profile of the variants |
| `score_omega_var5.py` | exact-match scoring of originals and variants |
| `analyse_matched.py` | accuracy drop from originals to variants |
| `select_all_three.py` | problems of the constraint benchmark |
| `check_omega_outputs.py` | sanity check of answer files |
| `verify_omega_variants5p.py` | check of the variant sheets: counts, ids, answers |
| `preview_omega_constraint.py`, `time_estimate_omega_constraint.py` | dry runs |

## Variants

```bash
python make_omega_bench.py --test
python make_omega_bench.py --out bench --splits test_in test_out --n 100 --seed 0
python make_omega_bench.py --export-xlsx variants5p --out bench
python regen_variants_matched.py --src variants5p --dst variants5p_matched --seed 42
python make_omega_bench.py --verify-sheets variants5p_matched
python make_omega_ids.py --symbolic variants5p_matched/omega_symbolic.xlsx \
    --out ../outputs/sample_ids_omega_n200_seed42.json --n 200 --seed 42

# run (see the root README for the API key), then score
python ../inference/closed_source_inference.py --provider openai --model-name gpt-5.5 \
    --dataset-name omega --sample-ids-file ../outputs/sample_ids_omega_n200_seed42.json \
    --output-dir ../outputs_omega_matched_s1
python score_omega_var5.py --dir ../outputs_omega_matched_s1
python analyse_matched.py --roots ../outputs_omega_matched_s1 ../outputs_omega_matched_s2 ../outputs_omega_matched_s3 \
    --models gpt-4.1=gpt-4.1 gpt-5.4-mini=gpt-5.4-mini_effort-low Qwen3-32B=Qwen3-32B
```

A problem gets variants only when its solver reproduces the gold answer;
every variant's answer is checked by an independent verifier.

## OMEGA-Constraint

```bash
python select_all_three.py --bench bench --out ../bench200_all3 --n 200
python ../common/add_incentive_sheets.py --dir ../bench200_all3 --prefix omega
python ../inference/closed_source_inference.py --provider openai --model-name gpt-5.5 \
    --dataset-name omega_constraint --constraint-dir ../bench200_all3 \
    --sample-n 200 --sample-seed 42 --output-dir ../outputs
python ../common/method_judge.py --which omega --bench ../bench200_all3/all_three__curated.jsonl \
    --outputs-root ../outputs --model gpt-5.5
python ../common/score_constraint.py --which omega --model gpt-5.5 --outputs ../outputs \
    --bench ../bench200_all3/all_three__curated.jsonl --report accuracy_table
python ../common/signif_table.py --which omega --model gpt-5.5 --outputs ../outputs \
    --bench ../bench200_all3/all_three__curated.jsonl
```

Length and character compliance are checked programmatically; method
compliance comes from the judge.
