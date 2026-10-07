# proposer-composer

The proposer-composer harness: DRAT and the transfer to the constraint
benchmarks, MacGyver and CreativityBench.

## Layout

```
drat/data/          test items, training puzzles, puzzle vocabulary
drat/scripts/       every stage of the pipeline and its SLURM launchers
drat/models/        fine-tuned proposers (created by the training launchers)
drat/outputs/       results (created at run time)
drat_full_decompose.py, sft_target_stats.py   DRAT score and SFT-set statistics
transfer_signif_strict.py                     significance tests of the transfer
```

`drat/scripts/models.py` lists the proposers and composers;
`drat/scripts/env.sh` sets `PROJECT`, `VENV` and the proxies for every launcher.

## DRAT

Run from this folder. The `#SBATCH` lines (partition, GPU type, time) are set for
the authors' cluster; adapt them to yours.

```bash
mkdir -p drat/logs                                     # SLURM writes the job logs here

# training data
sbatch drat/scripts/gen_drat.sbatch                    # regenerates the shipped puzzles and vocabulary, then the audit
sbatch drat/scripts/drat_propose_train.sbatch          # Qwen3-1.7B answers the puzzles
python drat/scripts/build_drat_sft.py --input drat/outputs/propose_train.xlsx

# fine-tuning
sbatch drat/scripts/train_proposers.sbatch
COMPOSER=qwen32 sbatch drat/scripts/train_self_adapter.sbatch
COMPOSER=olmo32 sbatch drat/scripts/train_self_adapter.sbatch
sbatch drat/scripts/teacher_ablation.sbatch

# proposers, composers and judge
sbatch drat/scripts/drat_sketch.sbatch
sbatch drat/scripts/drat_compose.sbatch
sbatch drat/scripts/drat_baselines.sbatch
sbatch drat/scripts/drat_pipe_random.sbatch

# results
python drat/scripts/stats_report.py
python drat/scripts/stats_report.py --dir drat/outputs/teacher_ablation/final --pair sm3_ce_t17 sm3_ce_t32
python drat/scripts/drat_official_score.py
```

## Transfer

```bash
BENCH=omega bash drat/scripts/run_bench_all.sh         # BENCH: omega, omnimath, macgyver, creativitybench
python drat/scripts/digest_percond_strict.py
python transfer_signif_strict.py
python drat/scripts/digest_percond_mean.py
python ../analysis/proposer_compliant.py
python drat/scripts/compute_budget2.py
```

`BENCH=omega` reads `../bench200_all3` from the Omega-Symbolic README. The
other benches read `../bench200_omnimath` (the `omnimath_*.xlsx` sheets exported
by `make_omnimath_bench.py`, restricted to the sampled ids),
`../bench200_creativitybench` (`cb_original.xlsx`, `cb_k01.xlsx` to `cb_k04.xlsx`)
and `../bench200_macgyver` (`mg_original.xlsx`, `mg_k01.xlsx` to `mg_k04.xlsx`),
one row per problem with the columns `id`, `subset`, `question` and `answer`;
the `k` sheets hold the k-changed-object variants from the benchmark folders in
that layout, and no script here builds them.

`BENCH_ROOT` points to the condition sheets, `DRAT_OUTPUTS` to the results,
and `LLMAPI_BASE_URL` / `LLMAPI_KEY` to the API used by the judges.
