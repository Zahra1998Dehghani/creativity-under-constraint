# Hugging Face datasets

The code of the two constraint-grid datasets on the Hugging Face Hub, with 600 problems each:

- [FunAILab/OMEGA-Constraint](https://huggingface.co/datasets/FunAILab/OMEGA-Constraint)
- [FunAILab/Omni-MATH-Constraint](https://huggingface.co/datasets/FunAILab/Omni-MATH-Constraint)

All commands run from `src/`:

```bash
python huggingface/build.py huggingface/out   # builds both datasets in huggingface/out/upload/
python huggingface/fingerprint.py --hub       # checks the datasets on the Hub
```

The build uses the generators in `Omega-Symbolic/` and `Omni-Math-Constraint/`, calls no model and is
deterministic. It ends with a comparison against the recorded fingerprints.

| File | Purpose |
|---|---|
| `build.py` | builds both datasets from the source benchmarks |
| `export.py` | checks every row and writes the Parquet files and dataset cards |
| `fingerprint.py` | compares a build, or the datasets on the Hub, with the recorded fingerprints |
| `bans.json` | the 600 Omni-MATH problems, with the banned method and an alternative for each (used here in place of the generator's keyword detection) |
| `solution_edits.json` | edits of the Omni-MATH reference solutions |
