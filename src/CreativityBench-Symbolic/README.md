# CreativityBench-Symbolic

Object-substituted variants of [CreativityBench](https://huggingface.co/datasets/chengq9/CreativityBench);
the recipient object stays unchanged.

## Files

```
find_symbolic_failures.py         items solved in the original but not in the variant
symbolic_creativitybench/
├── Config.json                   synonym groups and qualifying signatures
├── creativitybench_common.py     shared helpers
├── export_original.py            original problems for the inference scripts
├── make_symbolic_variants.py     symbolic dataset (all swappable objects renamed)
├── make_combination_variants.py  variants with k renamed objects
├── make_progressive_variants.py  cumulative k = 1..N variants
├── progressive_to_xlsx.py        per-k sheets of the progressive variants
├── creativitybench_noop.py       NoOp distractor variants
├── audit_symbolic.py             quality check of the symbolic dataset
├── audit_progressive.py          quality check of the progressive variants
└── analyze_by_k.py               accuracy per k
```

## Data

The generators download `chengq9/CreativityBench` from Hugging Face, or read a
local export with `--input <file.jsonl>`.

## Usage

```bash
cd symbolic_creativitybench

python export_original.py --out ../creativitybench/CreativityBench.xlsx

# k-changed-objects variants (k = 1..4), read by the inference scripts
python make_combination_variants.py --num-sources 200 --max-k 4 --combos 10 --seed 0

# symbolic dataset and its audit
python make_symbolic_variants.py --out-dir generated
python audit_symbolic.py generated/symbolic_multislot_comparison.jsonl --out generated/audit

# NoOp distractor variants, run from CreativityBench-Symbolic/ (default paths), read by the inference scripts
cd .. && python symbolic_creativitybench/creativitybench_noop.py
```

Options shared by the generators: `--group-match head|full` (match an item to
its group by head noun or full name) and `--solution-mode rewrite|exclude`
(rewrite the gold solution, or keep the objects it names fixed).
`make_combination_variants.py --report-only` prints how many sources qualify.
