#!/usr/bin/env python3
"""
Run Hugging Face models on the benchmark datasets and write one xlsx per condition
plus a .metadata.json. Original and symbolic (and optionally NoOp) run together on
the same sampled IDs.

Usage:
    python inference/hf_inference.py --model-name Qwen/Qwen3-32B --dataset-name omega \\
        --sample-ids-file outputs/sample_ids_omega_n200_seed42.json --max-new-tokens 2048
"""

from __future__ import annotations

import argparse
import json
import random
import time
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import os

# Project root is the src folder (this file lives in src/inference/); BENCH_ROOT overrides it.
PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))


def _bench_root() -> Path:
    return PROJECT_ROOT


BENCH = PROJECT_ROOT


# Excel-safe writing
# openpyxl rejects control chars other than \t \n \r; strip them before writing.
_ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Excel caps a cell at 32,767 characters; leave headroom for escaping.
_XLSX_CELL_CAP = 32000


def _save_xlsx(df: pd.DataFrame, path: Path) -> None:
    """Strip Excel-illegal control chars from string cells, then write .xlsx."""
    clean = df.copy()
    for col in clean.columns:
        clean[col] = clean[col].map(
            lambda v: _ILLEGAL_XLSX_RE.sub("", v) if isinstance(v, str) else v
        )
    clean.to_excel(path, index=False)


DATASET_CONFIGS = {

    "macgyver": {
        "id_column": "ID",
        "original": {
            "input_file": PROJECT_ROOT / "MacGyver-Symbolic" / "data" / "problem_solution_pair.xlsx",
            "problem_column": "Problem",
        },
        "symbolic": {
            # v2 data: carries the rewritten Solution_variant column
            "input_file": PROJECT_ROOT / "MacGyver-Symbolic" / "out_v2" / "problem_solution_pair_symbolic_all_replacements_1_filtered.xlsx",
            "problem_column": "Problem_variant",
        },
        "noop_original": {
            "input_file": PROJECT_ROOT / "MacGyver-Symbolic" / "out_v2" / "problem_solution_pair_NoOp_original.xlsx",
            "problem_column": "Problem_NoOp",
            "filter_column": "noop_generated",
        },
        "noop_symbolic": {
            "input_file": PROJECT_ROOT / "MacGyver-Symbolic" / "out_v2" / "problem_solution_pair_symbolic_all_replacements_1_filtered_NoOp.xlsx",
            "problem_column": "Problem_NoOp",
            "filter_column": "noop_generated",
        },
    },

    "creativitybench": {
        "id_column": "task_id",
        "original": {
            "input_file": PROJECT_ROOT / "CreativityBench-Symbolic" / "creativitybench" / "CreativityBench.xlsx",
            "problem_column": "problem",
        },
        "symbolic": {
            "input_file": PROJECT_ROOT / "CreativityBench-Symbolic" / "symbolic_creativitybench" / "generated" / "symbolic_multislot.xlsx",
            "problem_column": "problem",
        },
        "noop_original": {
            "input_file": PROJECT_ROOT / "CreativityBench-Symbolic" / "symbolic_creativitybench" / "creativitybench_noop" / "generated" / "CreativityBench_NoOp_original.xlsx",
            "problem_column": "problem_NoOp",
            "filter_column": "noop_generated",
        },
        "noop_symbolic": {
            "input_file": PROJECT_ROOT / "CreativityBench-Symbolic" / "symbolic_creativitybench" / "creativitybench_noop" / "generated" / "CreativityBench_NoOp_symbolic.xlsx",
            "problem_column": "problem_NoOp",
            "filter_column": "noop_generated",
        },
    },
}

# OMEGA files live in Omega-Symbolic/<variants dir>/. variants5p_matched is the default;
# variants5p is the earlier unmatched set.
OMEGA_VARIANTS_DIR_DEFAULT = "variants5p_matched"


def _omega_dataset_cfg(variants_dir: str) -> Dict[str, Any]:
    d = PROJECT_ROOT / "Omega-Symbolic" / variants_dir
    return {
        "id_column": "id",
        "original":      {"input_file": d / "omega_original.xlsx",      "problem_column": "question"},
        "symbolic":      {"input_file": d / "omega_symbolic.xlsx",      "problem_column": "question"},
        "noop_original": {"input_file": d / "omega_noop_original.xlsx", "problem_column": "question"},
        "noop_symbolic": {"input_file": d / "omega_noop_symbolic.xlsx", "problem_column": "question"},
    }


def set_omega_variants_dir(variants_dir: str) -> None:
    """Point the four omega entries at Omega-Symbolic/<variants_dir>/."""
    DATASET_CONFIGS["omega"] = _omega_dataset_cfg(variants_dir)


DATASET_CONFIGS["omega"] = _omega_dataset_cfg(OMEGA_VARIANTS_DIR_DEFAULT)

# Per-change-level configs for the controlled CreativityBench experiment
_CB_ORIGINAL = PROJECT_ROOT / "CreativityBench-Symbolic" / "creativitybench" / "CreativityBench.xlsx"
_CB_PROG_DIR = PROJECT_ROOT / "CreativityBench-Symbolic" / "symbolic_creativitybench" / "generated" / "progressive" / "xlsx"
for _k in range(1, 17):
    DATASET_CONFIGS[f"creativitybench_k{_k}"] = {
        "id_column": "task_id",
        "original": {"input_file": _CB_ORIGINAL, "problem_column": "problem"},
        "symbolic": {
            "input_file": _CB_PROG_DIR / f"creativitybench_symbolic_k{_k:02d}.xlsx",
            "problem_column": "problem",
        },
    }

# Per-change-level combination configs
_CB_COMBO_DIR = PROJECT_ROOT / "CreativityBench-Symbolic" / "symbolic_creativitybench" / "generated" / "combinations_dedup" / "xlsx_clean"
for _k in range(1, 17):
    DATASET_CONFIGS[f"creativitybench_combo_k{_k}"] = {
        "id_column": "task_id",
        "original": {"input_file": _CB_ORIGINAL, "problem_column": "problem"},
        "symbolic": {
            "input_file": _CB_COMBO_DIR / f"creativitybench_combo_k{_k:02d}.xlsx",
            "problem_column": "problem",
        },
    }


# MacGyver per-change-level combination configs: object-level combinations with a
# rewritten Solution_variant, from MacGyver-Symbolic/make_macgyver_combinations.py.
_MG_COMBO_DIR = PROJECT_ROOT / "MacGyver-Symbolic" / "data" / "combinations_v2"
for _k in range(0, 5):
    _f = _MG_COMBO_DIR / f"macgyver_combos_k{_k:02d}.xlsx"
    DATASET_CONFIGS[f"macgyver_combo_k{_k}"] = {
        "id_column": "base_ID",
        "original": {"input_file": _f, "problem_column": "Problem"},
        "symbolic": {"input_file": _f, "problem_column": "Problem_variant"},
    }

# Constraint-variant mode (OMEGA + Omni-MATH)
DATASET_CONFIGS["omega_constraint"]    = {"id_column": "id"}
DATASET_CONFIGS["omnimath_constraint"] = {"id_column": "id"}

OMEGA_CONSTRAINT_SHEETS = {
    "baseline":      "omega_original.xlsx",
    "length":        "omega_constraint_length.xlsx",
    "method":        "omega_constraint_method.xlsx",
    "char":          "omega_constraint_char.xlsx",
    "length_method": "omega_constraint_length_method.xlsx",
    "length_char":   "omega_constraint_length_char.xlsx",
    "method_char":   "omega_constraint_method_char.xlsx",
    "all":           "omega_constraint_all.xlsx",
}

# Omni-MATH reads only these sheets, never a glob, so stray files in
# --constraint-dir are ignored.
OMNIMATH_CONSTRAINT_SHEETS = {
    "baseline":      "omnimath_original.xlsx",
    "length":        "omnimath_constraint_length.xlsx",
    "method":        "omnimath_constraint_method.xlsx",
    "char":          "omnimath_constraint_char.xlsx",
    "length_method": "omnimath_constraint_length_method.xlsx",
    "length_char":   "omnimath_constraint_length_char.xlsx",
    "method_char":   "omnimath_constraint_method_char.xlsx",
    "all":           "omnimath_constraint_all.xlsx",
}

# dataset name -> {condition: sheet filename}
CONSTRAINT_SHEETS = {
    "omega_constraint":    OMEGA_CONSTRAINT_SHEETS,
    "omnimath_constraint": OMNIMATH_CONSTRAINT_SHEETS,
}

# Eval versions that are always run together
_BASE_VERSIONS = ("original", "symbolic")

# Eval versions added when --eval-noop is passed
_NOOP_VERSIONS = ("noop_original", "noop_symbolic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Hugging Face model inference on original, symbolic, and optionally "
            "NoOp versions of a dataset in a single run, using the same sampled IDs."
        )
    )

    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--dataset-name",
        required=True,
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset name.",
    )
    parser.add_argument("--eval-noop", action="store_true", default=False)
    parser.add_argument("--noop-only", action="store_true", default=False)
    parser.add_argument("--sample-only", action="store_true", default=False)
    parser.add_argument(
        "--all-variants",
        action="store_true",
        default=False,
        help=(
            "For symbolic conditions, evaluate ALL variant rows that belong to each "
            "chosen source id instead of randomly picking one."
        ),
    )
    parser.add_argument("--constraint-dir", type=Path, default=None)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        choices=["baseline", "length", "method", "char",
                 "length_method", "length_char", "method_char", "all"],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--sample-ids-file", type=Path, default=None)
    parser.add_argument("--sample-n", type=int, default=None)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--num-problems", type=int, default=None)
    parser.add_argument(
        "--versions", nargs="+",
        choices=["original", "symbolic", "noop_original", "noop_symbolic"],
        default=None,
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048,
                        help="generation budget per row.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-empty", action="store_true", default=False,
                        help="Treat 'empty' rows as terminal instead of retrying "
                             "them on --resume. Required for self-resubmitting job "
                             "chains, and preserves the fixed-budget design.")
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--omega-variants-dir", default=OMEGA_VARIANTS_DIR_DEFAULT,
                        help="dataset 'omega' only: subfolder of Omega-Symbolic/ holding "
                             "omega_original/symbolic/noop_*.xlsx. Default variants5p_matched "
                             "(the matched set); variants5p is "
                             "the earlier unmatched set.")

    return parser.parse_args()


def get_output_file(
    args: argparse.Namespace,
    eval_version: str,
    safe_model_name: str,
    sample_tag: str,
) -> Path:
    return (
        args.output_dir
        / args.dataset_name
        / eval_version
        / f"{args.dataset_name}_{eval_version}_{safe_model_name}{sample_tag}_answers.xlsx"
    )


def get_torch_dtype(dtype_name: str):
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def build_prompt(problem: str, dataset_name: str) -> str:
    base_dataset = dataset_name.replace("noop_", "").replace("_noop", "")
    base_dataset = re.sub(r"_(?:combo_)?k\d+$", "", base_dataset)

    # Constraint grids: the `question` column already holds the full prompt.
    if base_dataset.startswith("omega") or base_dataset.startswith("omnimath"):
        return problem

    if base_dataset == "macgyver":
        # Same as closed_source_inference.py: no .strip(), so whitespace matches what the
        # API batches received.
        return (
            f"{problem}\n\n"
            "Provide a feasible and efficient solution using only the available tools "
            "and respecting all stated constraints.\n\n"
            "Write the solution as Step1, Step2, etc.\n\n"
            "Include enough detail for the solution to be carried out successfully.\n\n"
            "If no feasible solution exists, state that it is not possible and briefly explain why."
        )

    if base_dataset == "creativitybench":
        return f"""
You are an expert at creative physical tool-use reasoning. Given the task description below, produce a feasible solution.

Rules:
1. Use only tools/items explicitly available in the task description.
2. Respect physical constraints if the task description restricts physical attributes such as size or state.
3. Provide practical steps that can actually be executed.
4. Do not involve any unnecessary steps to achieve the task's goal.
5. If a complete solution is impossible, return the best partial plan and explain why it cannot be completed.

TASK DESCRIPTION:
{problem}

Return JSON:
{{
  "solvable": "Yes or No",
  "solvable_explanation": "1-3 sentences about why the given task is solvable or not",
  "solution_steps": ["Step 1: ...", "Step 2: ...", "..."],
  "final_solution": "One concise paragraph that summarizes the full approach.",
  "used_tools": ["tool 1", "tool 2", "..."],
  "constraint_handling": [
    {{"constraint": "...", "handling": "..."}}
  ]
}}
""".strip()

    raise ValueError(f"No prompt template defined for dataset: {dataset_name}")


def sample_ids(
    ids: list,
    sample_n: Optional[int],
    sample_seed: int,
    dataset_name: str,
    output_dir: Path,
) -> list:
    rng = random.Random(sample_seed)
    if sample_n is None or sample_n >= len(ids):
        chosen = list(ids)
    else:
        chosen = rng.sample(list(ids), sample_n)
    ids_path = output_dir / f"sample_ids_{dataset_name}_n{len(chosen)}_seed{sample_seed}.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    ids_path.write_text(
        json.dumps({"dataset": dataset_name, "n": len(chosen),
                    "seed": sample_seed, "ids": chosen}, indent=2),
        encoding="utf-8",
    )
    print(f"  Sample IDs saved to: {ids_path}")
    return chosen


def _verify_noop(dataset_name: str, chosen_ids: list) -> None:
    cfg = DATASET_CONFIGS[dataset_name]
    if "noop_original" not in cfg or "original" not in cfg:
        return
    try:
        orig = pd.read_excel(cfg["original"]["input_file"])
        noop = pd.read_excel(cfg["noop_original"]["input_file"])
        id_col = cfg.get("id_column", "id")
        qcol   = cfg["original"]["problem_column"]
        nqcol  = cfg["noop_original"]["problem_column"]
        omap = dict(zip(orig[id_col].astype(str), orig[qcol]))
        nmap = dict(zip(noop[id_col].astype(str), noop[nqcol]))
        common = [i for i in chosen_ids if i in omap and i in nmap]
        n_diff = sum(omap[i] != nmap[i] for i in common)
        print(f"\nNoop verification: {n_diff}/{len(common)} questions have distractor added "
              f"({'all differ' if n_diff == len(common) else 'WARNING: some unchanged'})")
        for iid in common[:2]:
            orig_end = omap[iid].split("\n")[-3] if "\n" in omap[iid] else omap[iid][-80:]
            noop_end = nmap[iid].split("\n")[-3] if "\n" in nmap[iid] else nmap[iid][-80:]
            print(f"\n  ID: {iid}")
            print(f"  Original: ...{orig_end.strip()}")
            print(f"  Noop:     ...{noop_end.strip()}")
    except Exception as e:
        print(f"  [noop verify] skipped: {e}")


def load_version(
    dataset_name: str,
    eval_version: str,
    id_column: str,
    chosen_ids: list,
    sample_seed: int,
    output_file: Path,
    resume: bool,
    num_problems: Optional[int],
    sym_id_map: Optional[dict] = None,
    all_variants: bool = False,
) -> tuple:
    cfg            = DATASET_CONFIGS[dataset_name][eval_version]
    input_file     = cfg["input_file"]
    problem_column = cfg["problem_column"]
    filter_column  = cfg.get("filter_column")

    if resume and output_file.exists():
        print(f"  [{eval_version}] Resuming from: {output_file}")
        df = pd.read_excel(output_file)
    else:
        print(f"  [{eval_version}] Loading: {input_file}")
        df = pd.read_excel(input_file)
        if filter_column and filter_column in df.columns:
            before = len(df)
            df = df[df[filter_column] == True].copy()
            print(f"  [{eval_version}] Filtered to noop_generated==True: "
                  f"{len(df)}/{before} rows kept")

    if problem_column not in df.columns:
        raise ValueError(
            f"Problem column '{problem_column}' not found in {eval_version} file.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if id_column not in df.columns:
        print(f"  WARNING: id_column '{id_column}' not found in {eval_version} file. "
              f"Available: {df.columns.tolist()}")
        if num_problems is not None:
            df = df.head(num_problems).copy()
    else:
        rng = random.Random(sample_seed)
        is_sym_like = eval_version in ("symbolic", "noop_symbolic")
        keep_all = all_variants and is_sym_like

        if is_sym_like and sym_id_map is not None:
            groups: dict = {}
            for pos, raw_id in enumerate(df[id_column].astype(str)):
                groups.setdefault(raw_id, []).append(pos)
            chosen_positions = []
            for base_id in chosen_ids:
                raw_ids = sym_id_map.get(base_id, [])
                candidates = []
                for raw_id in raw_ids:
                    if raw_id in groups:
                        candidates.extend(groups[raw_id])
                if candidates:
                    if keep_all:
                        chosen_positions.extend(candidates)
                    else:
                        chosen_positions.append(rng.choice(candidates))
        else:
            groups = {}
            for pos, val in enumerate(df[id_column].astype(str)):
                groups.setdefault(val, []).append(pos)
            if keep_all:
                chosen_positions = [
                    pos for id_ in chosen_ids if id_ in groups for pos in groups[id_]
                ]
            else:
                chosen_positions = [
                    rng.choice(groups[id_]) for id_ in chosen_ids if id_ in groups
                ]

        df = df.iloc[chosen_positions].reset_index(drop=True)

    for col in ["prompt_used", "model_answer", "model_name",
                "dataset_name", "eval_version",
                "generation_status", "error_message"]:
        if col not in df.columns:
            df[col] = ""
        else:
            df[col] = df[col].fillna("").astype(str)

    if "generation_seconds" not in df.columns:
        df["generation_seconds"] = 0.0

    print(f"  [{eval_version}] {len(df)} rows ready.")
    return df, problem_column


def load_model_and_tokenizer(args: argparse.Namespace):
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("GPU count:", torch.cuda.device_count())

    torch_dtype = get_torch_dtype(args.dtype)

    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=torch_dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    return tokenizer, model


def make_chat_text(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )


def _strip_code_fence(text: str) -> str:
    """Remove a code fence that wraps the whole answer, or a leading ```json block (its content is the answer); any other fence is left as is."""
    text = (text or "").strip()
    if not text.startswith("```"):
        return text
    parts = text.split("```")
    if len(parts) < 3:
        return text
    block = parts[1]
    first, nl, rest = block.partition("\n")
    tag = first.strip()
    if re.fullmatch(r"[A-Za-z0-9_+-]*", tag):            # a bare language tag line
        body = rest if nl else ""
    elif re.match(r"json(?![A-Za-z0-9])", block, re.I):   # ```json{...} on one line
        tag, body = "json", block[4:]
    else:
        tag, body = "", block
    whole = len(parts) == 3 and parts[2].strip() == ""
    if whole or tag.lower() == "json":
        return body.strip()
    return text


def generate_batch(
    problems: List[str],
    tokenizer,
    model,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    dataset_name: str,
) -> List[str]:
    prompts    = [build_prompt(p, dataset_name) for p in problems]
    chat_texts = [make_chat_text(tokenizer, p) for p in prompts]

    model_inputs = tokenizer(
        chat_texts, return_tensors="pt", padding=True, truncation=True,
    )
    model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

    do_sample = temperature > 0
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    with torch.no_grad():
        generated_ids = model.generate(**model_inputs, **generation_kwargs)

    answers = []
    for i in range(len(chat_texts)):
        # left padding: generated tokens start at the padded input width
        output_ids = generated_ids[i][model_inputs["input_ids"].shape[1]:]
        answer     = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        answer = re.sub(r"<think>\s*</think>\s*", "", answer).strip()
        # strip a fence that wraps the whole answer, as closed_source_inference.py does
        answer = _strip_code_fence(answer)

        answers.append(answer)

    return answers


def get_pending_indices(df: pd.DataFrame, skip_empty: bool = False) -> List[int]:
    """Return indices of rows still needing generation.
    With skip_empty, 'empty' rows (budget spent on reasoning) are left alone.
    """
    st = df["generation_status"].fillna("").astype(str).str.strip()
    if skip_empty:
        return df[(st == "") | (st == "error")].index.tolist()
    answer_empty = (
        df["model_answer"].isna()
        | (df["model_answer"].astype(str).str.strip() == "")
    )
    not_success = st != "success"
    return df[answer_empty | not_success].index.tolist()

def run_inference_on_version(
    df: pd.DataFrame,
    problem_column: str,
    eval_version: str,
    output_file: Path,
    args: argparse.Namespace,
    tokenizer,
    model,
    input_file_override: Optional[str] = None,
) -> None:
    pending_indices = get_pending_indices(
        df, skip_empty=getattr(args, 'skip_empty', False))
    print(f"\n[{eval_version}] Total rows: {len(df)}  |  Pending: {len(pending_indices)}")

    start_time  = time.time()
    num_batches = range(0, len(pending_indices), args.batch_size)

    for batch_number, start in enumerate(tqdm(num_batches, desc=eval_version), start=1):
        batch_indices = pending_indices[start:start + args.batch_size]
        batch_problems = (
            df.loc[batch_indices, problem_column].fillna("").astype(str).tolist()
        )
        batch_prompts = [build_prompt(p, args.dataset_name) for p in batch_problems]
        batch_start_time = time.time()

        try:
            answers = generate_batch(
                problems=batch_problems,
                tokenizer=tokenizer,
                model=model,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                dataset_name=args.dataset_name,
            )
            batch_seconds = time.time() - batch_start_time
            for idx, prompt, answer in zip(batch_indices, batch_prompts, answers):
                # An empty answer is not a success: thinking models can spend the whole budget on
                # reasoning. Mark it 'empty' so --resume retries it.
                has_answer = bool(str(answer).strip())
                df.at[idx, "prompt_used"]        = prompt
                df.at[idx, "model_answer"]       = answer
                df.at[idx, "model_name"]         = args.model_name
                df.at[idx, "dataset_name"]       = args.dataset_name
                df.at[idx, "eval_version"]       = eval_version
                df.at[idx, "generation_status"]  = "success" if has_answer else "empty"
                df.at[idx, "error_message"]      = "" if has_answer else "empty model_answer"
                df.at[idx, "generation_seconds"] = batch_seconds / max(len(batch_indices), 1)

        except Exception as e:
            batch_seconds = time.time() - batch_start_time
            for idx, prompt in zip(batch_indices, batch_prompts):
                df.at[idx, "prompt_used"]       = prompt
                df.at[idx, "model_name"]        = args.model_name
                df.at[idx, "dataset_name"]      = args.dataset_name
                df.at[idx, "eval_version"]      = eval_version
                df.at[idx, "generation_status"] = "error"
                df.at[idx, "error_message"]     = str(e)
                df.at[idx, "generation_seconds"] = batch_seconds / max(len(batch_indices), 1)

        if batch_number % args.save_every == 0:
            _save_xlsx(df, output_file)
            print(f"  [{eval_version}] Progress saved to: {output_file}")

    _save_xlsx(df, output_file)
    elapsed = time.time() - start_time
    print(f"  [{eval_version}] Done in {elapsed:.1f}s  ->  {output_file}")

    # status summary, so an all-empty run (starved token budget) shows up at once
    st = df["generation_status"].fillna("").astype(str)
    n_ok, n_empty, n_err = (st == "success").sum(), (st == "empty").sum(), (st == "error").sum()
    print(f"  [{eval_version}] success={n_ok}  empty={n_empty}  error={n_err}")
    if n_empty:
        print(f"  [{eval_version}] WARNING: {n_empty} rows produced NO final answer "
              f"(max_new_tokens={args.max_new_tokens} may be too small for this model).")

    metadata: Dict[str, Any] = {
        "model_name":      args.model_name,
        "dataset_name":    args.dataset_name,
        "eval_version":    eval_version,
        "input_file":      input_file_override or str(
            DATASET_CONFIGS.get(args.dataset_name, {}).get(eval_version, {}).get("input_file", "")),
        "output_file":     str(output_file),
        "problem_column":  problem_column,
        "id_column":       args.id_column,
        "sample_ids_file": str(args.sample_ids_file) if args.sample_ids_file else None,
        "sample_n":        args.sample_n,
        "sample_seed":     args.sample_seed,
        "max_new_tokens":  args.max_new_tokens,
        "batch_size":      args.batch_size,
        "dtype":           args.dtype,
        "temperature":     args.temperature,
        "top_p":           args.top_p,
        "num_rows":        int(len(df)),
        "n_success":       int(n_ok),
        "n_empty":         int(n_empty),
        "n_error":         int(n_err),
        "elapsed_seconds": elapsed,
        "eval_noop":       args.eval_noop,
        "all_variants":    args.all_variants,
        "skip_empty":      getattr(args, "skip_empty", False),
        # record which dataset version this run used
        "dataset_generation": "v2",
    }
    meta_path = output_file.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"  [{eval_version}] Metadata saved to: {meta_path}")


def run_constraints(args: argparse.Namespace, tokenizer, model) -> None:
    """Run the constraint grid for a CONSTRAINT_SHEETS dataset on one shared id set.
    Every requested sheet must exist; without --sample-ids-file, ids come from the
    intersection of all sheets (closed_source_inference.py stratifies, so pass the file to match it).
    """
    sheets = CONSTRAINT_SHEETS[args.dataset_name]
    cdir   = args.constraint_dir or (BENCH / "bench200_all3")
    id_col = args.id_column or "id"
    conds  = args.conditions or list(sheets.keys())
    safe_model_name = Path(args.model_name).name.replace("/", "_")

    # every requested sheet must exist; without --conditions, missing sheets are skipped
    missing = [c for c in conds if not (cdir / sheets[c]).exists()]
    if missing and args.conditions:
        raise FileNotFoundError(
            f"--constraint-dir {cdir} is missing sheets for conditions {missing} "
            f"(expected e.g. {cdir / sheets[missing[0]]}). "
            f"Wrong directory for dataset '{args.dataset_name}'?"
        )
    for c in missing:
        print(f"  [skip] no sheet for condition '{c}' in {cdir}")
    conds = [c for c in conds if c not in missing]
    if not conds:
        raise FileNotFoundError(f"no condition sheets found in {cdir}")

    # shared id set
    if args.sample_ids_file and args.sample_ids_file.exists():
        chosen_ids = [str(i) for i in json.loads(
            args.sample_ids_file.read_text(encoding="utf-8"))["ids"]]
        print(f"  Loaded {len(chosen_ids)} ids from {args.sample_ids_file}")
    else:
        idsets = [set(pd.read_excel(cdir / sheets[c])[id_col].astype(str)) for c in conds]
        common = sorted(set.intersection(*idsets))
        print(f"  common ids across {len(idsets)} condition sheets: {len(common)}")
        print("  NOTE: no --sample-ids-file given. This sampling is NOT stratified and "
              "will NOT match closed_source_inference.py's id set for the same seed.")
        chosen_ids = sample_ids(common, args.sample_n, args.sample_seed,
                                args.dataset_name, args.output_dir)

    chosen_set = set(chosen_ids)
    print(f"  conditions : {conds}")
    print(f"  ids        : {len(chosen_ids)}  (dir: {cdir})")
    for c in conds:
        print(f"    {c:14s} <- {sheets[c]}")

    if tokenizer is None:
        return

    for cond in conds:
        sheet = cdir / sheets[cond]
        out_file = (args.output_dir / args.dataset_name / cond /
                    f"{args.dataset_name}_{cond}_{safe_model_name}"
                    f"_n{len(chosen_ids)}_seed{args.sample_seed}_answers.xlsx")
        out_file.parent.mkdir(parents=True, exist_ok=True)

        if args.resume and out_file.exists():
            print(f"  [{cond}] Resuming from: {out_file}")
            df = pd.read_excel(out_file)
        else:
            df = pd.read_excel(sheet)
            df = df[df[id_col].astype(str).isin(chosen_set)].reset_index(drop=True)
            if len(df) != len(chosen_ids):
                print(f"  [{cond}] WARNING: {len(df)} rows matched, expected "
                      f"{len(chosen_ids)} - some ids are missing from {sheet.name}.")

        if "question" not in df.columns:
            raise ValueError(f"'question' column not found in {sheet}. "
                             f"Columns: {df.columns.tolist()}")

        for col in ["prompt_used", "model_answer", "model_name", "dataset_name",
                    "eval_version", "generation_status", "error_message"]:
            df[col] = df[col].fillna("").astype(str) if col in df.columns else ""
        if "generation_seconds" not in df.columns:
            df["generation_seconds"] = 0.0

        run_inference_on_version(
            df=df, problem_column="question", eval_version=cond,
            output_file=out_file, args=args, tokenizer=tokenizer, model=model,
            input_file_override=str(sheet),
        )


# Older name kept as an alias
def run_omega_constraints(args: argparse.Namespace, tokenizer, model) -> None:
    return run_constraints(args, tokenizer, model)


def _validate_noop_support(dataset_name: str) -> None:
    cfg = DATASET_CONFIGS.get(dataset_name, {})
    missing = [v for v in _NOOP_VERSIONS if v not in cfg]
    if missing:
        raise ValueError(
            f"--eval-noop is not yet supported for dataset '{dataset_name}'. "
            f"Missing config keys: {missing}."
        )


def _build_noop_sym_id_map(
    dataset_name: str,
    id_column: str,
    orig_ids: set,
) -> Optional[dict]:
    noop_sym_file = DATASET_CONFIGS[dataset_name]["noop_symbolic"]["input_file"]
    df_raw        = pd.read_excel(noop_sym_file)
    if id_column not in df_raw.columns:
        return None
    raw_ids   = df_raw[id_column].astype(str)
    sample_id = raw_ids.iloc[0]
    if sample_id in orig_ids:
        return None
    for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
        if sep in sample_id:
            candidate = sample_id.split(sep)[0]
            if candidate in orig_ids:
                sym_id_map: dict = {}
                for raw_id in raw_ids:
                    base = raw_id.split(sep)[0]
                    sym_id_map.setdefault(base, []).append(raw_id)
                print(f"  [noop_symbolic] Detected ID suffix '{sep}...' - sym_id_map built")
                return sym_id_map
    return None


def main() -> None:
    args = parse_args()

    if args.dataset_name == "omega":
        set_omega_variants_dir(args.omega_variants_dir)
        print(f"OMEGA files  : Omega-Symbolic/{args.omega_variants_dir}/")
    dataset_cfg = DATASET_CONFIGS[args.dataset_name]
    if args.id_column is None:
        args.id_column = dataset_cfg.get("id_column", "ID")

    # Constraint-variant mode (OMEGA, Omni-MATH, ...)
    if args.dataset_name in CONSTRAINT_SHEETS:
        print(f"{args.dataset_name} constraint-variant mode")
        print(f"Model        : {args.model_name}")
        tok, mdl = (None, None) if args.sample_only else load_model_and_tokenizer(args)
        run_constraints(args, tok, mdl)
        print("\nAll done.")
        return

    if args.noop_only:
        args.eval_noop = True
    if args.versions and any(v in args.versions for v in _NOOP_VERSIONS):
        args.eval_noop = True
    if args.eval_noop:
        _validate_noop_support(args.dataset_name)

    safe_model_name = Path(args.model_name).name.replace("/", "_")

    if args.sample_n is not None:
        sample_tag = f"_n{args.sample_n}_seed{args.sample_seed}"
    elif args.num_problems is not None:
        sample_tag = f"_first{args.num_problems}"
    else:
        sample_tag = "_all"

    if args.versions:
        versions_to_run = list(args.versions)
    elif args.noop_only:
        versions_to_run = list(_NOOP_VERSIONS)
    else:
        versions_to_run = list(_BASE_VERSIONS)
        if args.eval_noop:
            versions_to_run += list(_NOOP_VERSIONS)

    output_files = {
        v: get_output_file(args, v, safe_model_name, sample_tag)
        for v in versions_to_run
    }
    for p in output_files.values():
        p.parent.mkdir(parents=True, exist_ok=True)

    print(f"Dataset      : {args.dataset_name}")
    print(f"Model        : {args.model_name}")
    print(f"Eval versions: {versions_to_run}")
    for v, p in output_files.items():
        print(f"  {v:20s} -> {p}")
    print(f"Batch size   : {args.batch_size}")
    if args.eval_noop:
        print("NoOp         : ENABLED")
    if args.all_variants:
        print("All variants : ENABLED (every symbolic combination per source)")

    # Resolve sample IDs
    if args.sample_ids_file is not None:
        if not args.sample_ids_file.exists():
            import sys
            print(f"[ERROR] --sample-ids-file not found: {args.sample_ids_file}")
            sys.exit(1)
        data       = json.loads(args.sample_ids_file.read_text(encoding="utf-8"))
        chosen_ids = [str(i) for i in data["ids"]]
        args.sample_seed = data.get("seed", args.sample_seed)
        if args.sample_n is not None and args.sample_n < len(chosen_ids):
            chosen_ids = chosen_ids[:args.sample_n]

        print(f"\nLoading sample IDs from file: {args.sample_ids_file}")
        print(f"  {len(chosen_ids)} IDs (seed={args.sample_seed})")

        orig_ids   = set(
            pd.read_excel(dataset_cfg["original"]["input_file"])
            [args.id_column].astype(str).unique()
        )
        sym_df_raw  = pd.read_excel(dataset_cfg["symbolic"]["input_file"])
        raw_sym_ids = sym_df_raw[args.id_column].astype(str)
        sample_sym  = raw_sym_ids.iloc[0]
        suffix = ""
        if sample_sym not in orig_ids:
            for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
                if sep in sample_sym:
                    candidate = sample_sym.split(sep)[0]
                    if candidate in orig_ids:
                        suffix = sep
                        break
        if suffix:
            sym_id_map: dict = {}
            for raw_id in raw_sym_ids:
                base = raw_id.split(suffix)[0]
                sym_id_map.setdefault(base, []).append(raw_id)
            args._sym_id_map = sym_id_map
            print(f"  Detected symbolic suffix '{suffix}...' - sym_id_map built")
        else:
            args._sym_id_map = None

        if args.eval_noop:
            args._noop_sym_id_map = _build_noop_sym_id_map(
                args.dataset_name, args.id_column, orig_ids
            )

        sample_tag   = f"_n{len(chosen_ids)}_seed{args.sample_seed}"
        output_files = {
            v: get_output_file(args, v, safe_model_name, sample_tag)
            for v in versions_to_run
        }
        for p in output_files.values():
            p.parent.mkdir(parents=True, exist_ok=True)

    else:
        print(f"\nFinding common IDs between original and symbolic files...")
        orig_df_raw = pd.read_excel(dataset_cfg["original"]["input_file"])
        sym_df_raw  = pd.read_excel(dataset_cfg["symbolic"]["input_file"])

        if args.id_column in orig_df_raw.columns and args.id_column in sym_df_raw.columns:
            orig_ids    = set(orig_df_raw[args.id_column].astype(str).unique())
            raw_sym_ids = sym_df_raw[args.id_column].astype(str)
            sample_sym  = raw_sym_ids.iloc[0]
            suffix = ""
            if sample_sym not in orig_ids:
                for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
                    if sep in sample_sym:
                        candidate = sample_sym.split(sep)[0]
                        if candidate in orig_ids:
                            suffix = sep
                            break
            if suffix:
                print(f"  Detected symbolic ID suffix pattern: '{suffix}...' - stripping for matching")
                sym_ids_normalized = set(s.split(suffix)[0] for s in raw_sym_ids)
                sym_id_map = {}
                for raw_id in raw_sym_ids:
                    base = raw_id.split(suffix)[0]
                    sym_id_map.setdefault(base, []).append(raw_id)
                args._sym_id_map = sym_id_map
            else:
                sym_ids_normalized = set(raw_sym_ids.unique())
                args._sym_id_map   = None

            common_ids = sorted(orig_ids & sym_ids_normalized)
            print(f"  Original file : {len(orig_ids)} unique IDs")
            print(f"  Symbolic file : {len(sym_ids_normalized)} unique IDs")
            print(f"  Common IDs    : {len(common_ids)}")

            if args.sample_n is not None and args.sample_n > len(common_ids):
                print(f"  WARNING: --sample-n {args.sample_n} > common IDs {len(common_ids)}. "
                      f"Using all {len(common_ids)} common IDs.")

            chosen_ids = sample_ids(
                ids=common_ids,
                sample_n=args.sample_n,
                sample_seed=args.sample_seed,
                dataset_name=args.dataset_name,
                output_dir=args.output_dir,
            )
            print(f"  Sampled       : {len(chosen_ids)} IDs (same set for all versions)")

            if args.eval_noop:
                args._noop_sym_id_map = _build_noop_sym_id_map(
                    args.dataset_name, args.id_column, orig_ids
                )
        else:
            print(f"  WARNING: id_column '{args.id_column}' not found in one or both files.")
            chosen_ids            = None
            args._sym_id_map      = None
            args._noop_sym_id_map = None

    if args.sample_only:
        _verify_noop(args.dataset_name, chosen_ids or [])
        print(f"\nDone. {len(chosen_ids or [])} sample IDs saved.")
        ids_path = args.output_dir / f"sample_ids_{args.dataset_name}_n{len(chosen_ids or [])}_seed{args.sample_seed}.json"
        print(f"  python hf_inference.py --model-name ... --dataset-name {args.dataset_name} "
              f"--eval-noop --sample-ids-file {ids_path} --batch-size 4 --max-new-tokens {args.max_new_tokens}")
        return

    print("\nLoading datasets...")
    loaded: dict = {}
    for version in versions_to_run:
        if version == "noop_symbolic":
            this_sym_id_map = getattr(args, "_noop_sym_id_map", None)
        elif version == "symbolic":
            this_sym_id_map = getattr(args, "_sym_id_map", None)
        else:
            this_sym_id_map = None

        df, prob_col = load_version(
            dataset_name=args.dataset_name,
            eval_version=version,
            id_column=args.id_column,
            chosen_ids=chosen_ids,
            sample_seed=args.sample_seed,
            output_file=output_files[version],
            resume=args.resume,
            num_problems=args.num_problems,
            sym_id_map=this_sym_id_map,
            all_variants=getattr(args, "all_variants", False),
        )
        loaded[version] = (df, prob_col)

    print("\nLoading model...")
    tokenizer, model = load_model_and_tokenizer(args)

    for version in versions_to_run:
        df, prob_col = loaded[version]
        run_inference_on_version(
            df=df, problem_column=prob_col, eval_version=version,
            output_file=output_files[version], args=args,
            tokenizer=tokenizer, model=model,
        )

    print("\nAll done.")
    for v, p in output_files.items():
        print(f"  {v:20s} -> {p}")


if __name__ == "__main__":
    main()