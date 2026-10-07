# MacGyver-Symbolic

Object-substituted variants of [MacGyver](https://github.com/allenai/MacGyver).

## Files

| File | Purpose |
|---|---|
| `macgyver_symbolic_pipeline.py` | symbolic dataset: one variant per problem |
| `make_macgyver_combinations.py` | variants with k renamed objects, one workbook per k |
| `diagnose_pipeline.py` | rule coverage and quality diagnostics |
| `find_symbolic_failures.py` | items solved in the original but not in the variant |
| `macgyver_noop.py` | NoOp distractor variants |
| `symbolic_rules.json` | object phrase → symbol |
| `slot_values.json` | symbol → replacement phrases |
| `object_aliases.json` | phrases that name the same object (`car` / `vehicle`) |

## Usage

```bash
mkdir -p data   # put problem_solution_pair.xlsx here

# symbolic dataset
python macgyver_symbolic_pipeline.py --input-excel data/problem_solution_pair.xlsx \
    --output-dir out_v2 --symbolic-rules-json symbolic_rules.json \
    --slot-values-json slot_values.json --num-variants 1

# k-changed-objects variants (k = 0..4), read by the inference scripts
python make_macgyver_combinations.py --input-excel data/problem_solution_pair.xlsx \
    --symbolic-rules-json symbolic_rules.json --slot-values-json slot_values.json \
    --output-dir data/combinations_v2 --num-problems 200 --combos-per-k 10 --k-max 4 --seed 42

# NoOp distractor variants, read by the inference scripts
python macgyver_noop.py --input-excel data/problem_solution_pair.xlsx \
    --output-excel out_v2/problem_solution_pair_NoOp_original.xlsx
python macgyver_noop.py --input-excel out_v2/problem_solution_pair_symbolic_all_replacements_1_filtered.xlsx \
    --problem-column Problem_variant --solution-column Solution_variant \
    --output-excel out_v2/problem_solution_pair_symbolic_all_replacements_1_filtered_NoOp.xlsx

# rule coverage
python diagnose_pipeline.py --input-excel data/problem_solution_pair.xlsx \
    --symbolic-rules-json symbolic_rules.json --slot-values-json slot_values.json \
    --output-dir data/diagnostics
```

The gold solution is rewritten with the same substitutions (`Solution_variant`).
The drink families in `slot_values.json` (`DRINK_B`, `DRINK_STAIN_B`, ...) share
one index, so their lists must stay parallel.
