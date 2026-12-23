<div align="center">

# Getting It Right, Under Constraint:<br>Evaluating and Improving LLM Creativity

<p><small>
<a href="https://zahra-dehghanighobadi.carrd.co/#">Zahra&nbsp;Dehghanighobadi</a><sup>1</sup> &nbsp;&nbsp;
<a href="https://www.utn.de/person/kilian-ruess/">Kilian&nbsp;Rueß</a><sup>2</sup> &nbsp;&nbsp;
<a href="https://www.utu.fi/en/people/jarno-tuominen">Jarno&nbsp;Tuominen</a><sup>3</sup> &nbsp;&nbsp;
<a href="https://steffeneger.github.io/">Steffen&nbsp;Eger</a><sup>4</sup> &nbsp;&nbsp;
<a href="https://christophhertrich.gitlab.io/">Christoph&nbsp;Hertrich</a><sup>2</sup> &nbsp;&nbsp;
<a href="https://yukimasano.github.io/">Yuki&nbsp;M.&nbsp;Asano</a><sup>1</sup>
</small></p>

<p><small>
<sup>1</sup>Fundamental AI Lab, University of Technology Nuremberg<br>
<sup>2</sup>Applied Discrete Mathematics Lab, University of Technology Nuremberg<br>
<sup>3</sup>Department of Psychology and Speech-Language Pathology, University of Turku<br>
<sup>4</sup>Natural Language Learning &amp; Generation Lab, University of Technology Nuremberg
</small></p>

<br>

<p align="center">
  <a href="https://arxiv.org/abs/2612.35267"><img src="https://img.shields.io/badge/arXiv-2612.35267-B31B1B?style=flat&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.35267"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Paper-FFD21E?style=flat" alt="Hugging Face paper"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python&logoColor=FFD43B&labelColor=3A3A3A" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2EA44F?style=flat&labelColor=3A3A3A" alt="License: MIT"></a>
</p>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/teaser_dark.png?v=2">
  <img src="assets/teaser_light.png?v=2" alt="Solving under constraint, the five factors of creativity, and the proposer-composer harness" width="100%">
</picture>

</div>

**Left:** under a method ban, a frontier model alone reapplies the banned method under a new name.
**Middle:** the five factors that shape creative work, each with its counterpart in our experiments.
**Right:** a small proposer brainstorms candidate solutions; a larger composer develops them into an answer that respects the constraint.

---

## TL;DR

One psychological account defines creativity as constrained problem solving,
shaped by five situational factors: pressure, pleasure, opportunity,
prototypes, and helpers. We evaluate LLM creativity by imposing constraint and
varying its situational factors on two math benchmarks, and we improve it by
introducing a proposer-composer harness based on stage theories of
creativity: a small proposer brainstorms candidates, which a larger composer
develops into its own answer.

---

## Repository Structure

```
creativity-under-constraint/
├── src/
│   ├── MacGyver-Symbolic/          object-substituted MacGyver variants
│   ├── CreativityBench-Symbolic/   recipient-preserving CreativityBench variants
│   ├── Omega-Symbolic/             OMEGA variants + OMEGA-Constraint grid
│   ├── Omni-Math-Constraint/       Omni-MATH-Constraint grid + library-ban benchmark
│   ├── huggingface/                builds the datasets on the Hugging Face Hub
│   ├── proposer-composer/          DRAT + proposer-composer harness
│   ├── common/                     method-compliance judge, constraint scoring and tables, threat and reward sheets
│   ├── inference/                  API + Hugging Face inference, LLM judges
│   └── analysis/                   statistical analyses
└── assets/                         figures for this README
```

Each benchmark folder and `proposer-composer/` has its own README with the commands.

---

## Installation

```bash
git clone https://github.com/Zahra1998Dehghani/creativity-under-constraint.git
cd creativity-under-constraint

python -m venv myenv && source myenv/bin/activate
pip install -r requirements.txt
```

---

## Data

The repository ships the **generators and their rule sets**, not the source
benchmarks.

| Benchmark | Source |
|---|---|
| MacGyver | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/github-logo-dark.svg"><img src="assets/github-logo.svg" alt="GitHub" height="16" align="absmiddle"></picture>&nbsp;<small>[allenai/MacGyver](https://github.com/allenai/MacGyver)</small> |
| CreativityBench | <img src="assets/hf-logo.svg" alt="Hugging Face" height="16" align="absmiddle">&nbsp;<small>[chengq9/CreativityBench](https://huggingface.co/datasets/chengq9/CreativityBench)</small> |
| OMEGA | <img src="assets/hf-logo.svg" alt="Hugging Face" height="16" align="absmiddle">&nbsp;<small>[allenai/omega-explorative](https://huggingface.co/datasets/allenai/omega-explorative)</small> |
| Omni-MATH | <img src="assets/hf-logo.svg" alt="Hugging Face" height="16" align="absmiddle">&nbsp;<small>[KbsdJames/Omni-MATH](https://huggingface.co/datasets/KbsdJames/Omni-MATH)</small> |
| DRAT | <picture><source media="(prefers-color-scheme: dark)" srcset="assets/arxiv-logo-dark.svg"><img src="assets/arxiv-logo.svg" alt="arXiv" height="16" align="absmiddle"></picture>&nbsp;<small>[2605.13450](https://arxiv.org/abs/2605.13450)</small> |

The constraint grids are on the Hugging Face Hub, with 600 problems each:
[OMEGA-Constraint](https://huggingface.co/datasets/FunAILab/OMEGA-Constraint) and
[Omni-MATH-Constraint](https://huggingface.co/datasets/FunAILab/Omni-MATH-Constraint)
(built with [`src/huggingface/`](src/huggingface)).

The source datasets on Hugging Face are downloaded by the scripts and the DRAT test items are
included; the MacGyver workbook `problem_solution_pair.xlsx` goes in `src/MacGyver-Symbolic/data/`.

Model outputs and judge files are not part of the repository. Every script
writes them under the working directory, and the analysis scripts read them
from there.

---

## Quick Start

Every benchmark follows the same steps: **build → run → judge → score**.
Here is Omni-MATH-Constraint as an example, run from `src/`:

```bash
cd src

# 1. Build the constraint grid and export the sheets
cd Omni-Math-Constraint
python make_omnimath_bench.py --out omnimath_bench --n -1 --require length method char
python make_omnimath_bench.py --export-xlsx omnimath_bench --xlsx-out omnimath_xlsx
cd ..
python common/add_incentive_sheets.py --dir Omni-Math-Constraint/omnimath_xlsx --prefix omnimath

# 2. Run a model (inference/hf_inference.py for local models)
export OPENAI_API_KEY=...        # OPENROUTER_API_KEY / ANTHROPIC_API_KEY for the other providers
python inference/closed_source_inference.py --provider openai --model-name gpt-5.5 \
    --dataset-name omnimath_constraint --constraint-dir Omni-Math-Constraint/omnimath_xlsx \
    --sample-n 200 --sample-seed 42 --output-dir outputs

# 3. Judge method compliance, then score
python common/method_judge.py --which omnimath --bench Omni-Math-Constraint/omnimath_bench \
    --outputs-root outputs --model gpt-5.5
python common/score_constraint.py --which omnimath --bench Omni-Math-Constraint/omnimath_bench \
    --outputs outputs --model gpt-5.5 --report accuracy_table
```

`--model` is matched as a substring of the answer file names, so pass the tag
the inference script put there (`gpt-5.5`, or `Qwen3-32B` for a local model).

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{dehghanighobadi2026constraint,
  title   = {Getting It Right, Under Constraint: Evaluating and Improving LLM Creativity},
  author  = {Dehghanighobadi, Zahra and Rue{\ss}, Kilian and Tuominen, Jarno and
             Eger, Steffen and Hertrich, Christoph and Asano, Yuki M.},
  journal = {arXiv preprint arXiv:2612.35267},
  year    = {2026}
}
```

---

## License

The code is released under the [MIT License](LICENSE). The source benchmarks
and the DRAT test items keep the licenses of their original authors.
