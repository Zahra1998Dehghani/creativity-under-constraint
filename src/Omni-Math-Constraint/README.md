# Omni-Math-Constraint

The Omni-MATH-Constraint benchmark, built on
[Omni-MATH](https://huggingface.co/datasets/KbsdJames/Omni-MATH), and the
library-ban benchmark.

## Files

| File | Purpose |
|---|---|
| `make_omnimath_bench.py` | constraint conditions and sheets |
| `rebuild_omnimath_xlsx_from_answers.py` | sheets of the problems of a finished run |
| `method_compliance_by_subject.py` | method compliance per subject |
| `make_omnimath_bench_library.py` | library-ban benchmark |
| `patch_fallback_bans.py`, `fallback_bans.json` | hand-assigned bans |
| `lib_appendix_stats.py` | accuracy, violations and step use of the library runs |
| `lib_signif.py` | paired tests of the library runs |
| `preview_omnimath_constraint.py`, `time_estimate_omnimath_constraint.py` | dry runs |

## Omni-MATH-Constraint

All commands run from `src/`.

```bash
cd Omni-Math-Constraint
python make_omnimath_bench.py --out omnimath_bench --n -1 --require length method char
python make_omnimath_bench.py --export-xlsx omnimath_bench --xlsx-out omnimath_xlsx
cd ..
python common/add_incentive_sheets.py --dir Omni-Math-Constraint/omnimath_xlsx --prefix omnimath
python common/method_judge.py --which omnimath --bench Omni-Math-Constraint/omnimath_bench \
    --outputs-root outputs --model gpt-5.5
python common/score_constraint.py --which omnimath --bench Omni-Math-Constraint/omnimath_bench \
    --outputs outputs --model gpt-5.5 --report accuracy_table
python common/signif_table.py --which omnimath --bench Omni-Math-Constraint/omnimath_bench \
    --outputs outputs --model gpt-5.5
```

`add_incentive_sheets.py` writes the threat and reward sheets. Local models run
the same sheets through `inference/hf_inference.py`; their threat and reward
runs go through `inference/closed_source_inference.py --base-url` against an
OpenAI-compatible server. Runs at larger token budgets go to
`outputs_ablation/<model>_budget_<N>/`; `method_judge.py --ablation-root
outputs_ablation` judges all of them.

## Library ban

```bash
cd Omni-Math-Constraint
python make_omnimath_bench_library.py --from-bench omnimath_bench \
    --ids-file ../outputs/sample_ids_omnimath_constraint_n200_seed42.json --out omnimath_lib_matched
python patch_fallback_bans.py omnimath_lib_matched
cd ..
python inference/closed_source_inference.py --provider openai --model-name gpt-5.5 \
    --dataset-name omnimath_lib_all --constraint-dir Omni-Math-Constraint/omnimath_lib_matched \
    --output-dir outputs_omnimath_gpt-5.5       # ban; omnimath_lib_free for the open condition
python Omni-Math-Constraint/lib_appendix_stats.py --root . --out lib_appendix
python Omni-Math-Constraint/lib_signif.py --notool gpt-5.5=outputs/omnimath_constraint/baseline/omnimath_constraint_baseline_gpt-5.5_effort-low_n200_seed42_answers.xlsx
```

The model runs as an agent with a Python tool that raises `ImportError` on the
banned library. The tool executes the model's code in a plain subprocess on the
local machine, with a 15-second limit and no sandbox; run these conditions in a
container or a virtual machine.
