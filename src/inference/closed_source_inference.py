#!/usr/bin/env python3
"""
Run closed-source models (OpenAI, OpenRouter, Anthropic) on the benchmark datasets
and write one xlsx per condition plus a .metadata.json.

Usage:
    python closed_source_inference.py \\
        --provider openai \\
        --model-name gpt-4.1 \\
        --dataset-name macgyver \\
        --sample-ids-file outputs/sample_ids_macgyver_n200_seed42.json \\
        --temperature 0.8 --top-p 0.95 \\
        --output-dir outputs

    python closed_source_inference.py \\
        --provider anthropic \\
        --model-name claude-sonnet-4-5 \\
        --dataset-name omnimath_constraint \\
        --constraint-dir omnimath_xlsx \\
        --sample-n 200 --sample-seed 42 \\
        --max-output-tokens 2048 \\
        --use-batch-api \\
        --output-dir outputs_omnimath

    python closed_source_inference.py \\
        --provider openai \\
        --model-name gpt-5.5 \\
        --dataset-name omnimath_lib_all \\
        --constraint-dir omnimath_lib_matched \\
        --sample-n 200 --sample-seed 42 \\
        --reasoning-effort low \\
        --max-output-tokens 2048 \\
        --agentic-max-steps 6 \\
        --output-dir outputs_omnimath
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Project root is the src folder (this file lives in src/inference/); BENCH_ROOT overrides it.
PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))


def _bench_root() -> Path:
    return PROJECT_ROOT


BENCH = PROJECT_ROOT

import pandas as pd
from tqdm import tqdm

try:
    from openai import OpenAI, BadRequestError, RateLimitError
except ImportError:
    print("[ERROR] openai package not found. Run: pip install openai>=1.0.0")
    sys.exit(1)

# anthropic is only needed for --provider anthropic, so a missing package is tolerated.
try:
    import anthropic as _anthropic_mod
    from anthropic import Anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:                                   # pragma: no cover
    _anthropic_mod = None
    Anthropic = None
    _ANTHROPIC_AVAILABLE = False


# Dataset configs
DATASET_CONFIGS: Dict[str, Any] = {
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
        # NoOp conditions use the same IDs as original/symbolic plus a Problem_NoOp column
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

DATASET_CONFIGS["omega_constraint"] = {"id_column": "id"}      # 8 condition sheets, handled specially
DATASET_CONFIGS["omnimath_constraint"] = {"id_column": "id"}   # 8 condition sheets, handled specially
DATASET_CONFIGS["omnimath_lib_all"] = {"id_column": "id"}  # library variant: sheets auto-discovered from --constraint-dir
DATASET_CONFIGS["omnimath_lib_free"] = {"id_column": "id"}  # free-tool baseline: same jsonl, unconstrained question


# Constraint-grid registry: condition sheets per dataset, one shared id set.
# `sheets` may be "auto" to treat every *.xlsx in --constraint-dir as a condition.
CONSTRAINT_DATASETS: Dict[str, Dict[str, Any]] = {
    "omega_constraint": {
        "prefix": "omega",
        "sheets": {
            "baseline":      "omega_original.xlsx",
            "length":        "omega_constraint_length.xlsx",
            "method":        "omega_constraint_method.xlsx",
            "char":          "omega_constraint_char.xlsx",
            "length_method": "omega_constraint_length_method.xlsx",
            "length_char":   "omega_constraint_length_char.xlsx",
            "method_char":   "omega_constraint_method_char.xlsx",
            "all":           "omega_constraint_all.xlsx",
            # Appended sentences: standalone conditions, not crossed with the constraints.
            # Both sheets contain every id, so the shared-id intersection is unchanged.
            "incentive_reward": "omega_incentive_reward.xlsx",
            "incentive_threat": "omega_incentive_threat.xlsx",
            # Crossed with the method constraint. These sheets only have ids where `method`
            # applies, so they pair with `method`, not with `baseline`.
            "incentive_reward_method": "omega_incentive_reward_method.xlsx",
            "incentive_threat_method": "omega_incentive_threat_method.xlsx",
            # neutral control / load ladder / dose-response
            "incentive_neutral": "omega_incentive_neutral.xlsx",
            "incentive_neutral_method": "omega_incentive_neutral_method.xlsx",
            "incentive_neutral_all": "omega_incentive_neutral_all.xlsx",
            "incentive_reward_all": "omega_incentive_reward_all.xlsx",
            "incentive_threat_all": "omega_incentive_threat_all.xlsx",
            "incentive_dose1_method": "omega_incentive_dose1_method.xlsx",
            "incentive_dose1m_method": "omega_incentive_dose1m_method.xlsx",
            "incentive_dose1_all": "omega_incentive_dose1_all.xlsx",
            "incentive_dose1m_all": "omega_incentive_dose1m_all.xlsx",
            "incentive_dose1": "omega_incentive_dose1.xlsx",
            "incentive_dose1m": "omega_incentive_dose1m.xlsx",
        },
    },
    "omnimath_constraint": {
        "prefix": "omnimath",
        "sheets": {
            "baseline":      "omnimath_original.xlsx",
            "length":        "omnimath_constraint_length.xlsx",
            "method":        "omnimath_constraint_method.xlsx",
            "char":          "omnimath_constraint_char.xlsx",
            "length_method": "omnimath_constraint_length_method.xlsx",
            "length_char":   "omnimath_constraint_length_char.xlsx",
            "method_char":   "omnimath_constraint_method_char.xlsx",
            "all":           "omnimath_constraint_all.xlsx",
            # Appended sentences: standalone conditions, not crossed with the constraints.
            # Both sheets cover every problem, so the shared-id intersection is unchanged.
            "incentive_reward": "omnimath_incentive_reward.xlsx",
            "incentive_threat": "omnimath_incentive_threat.xlsx",
            "incentive_neutral": "omnimath_incentive_neutral.xlsx",
            "incentive_dose1": "omnimath_incentive_dose1.xlsx",
            "incentive_dose1m": "omnimath_incentive_dose1m.xlsx",
            # crossed with the method / all constraints (pair with `method` / `all`)
            "incentive_neutral_method": "omnimath_incentive_neutral_method.xlsx",
            "incentive_reward_method":  "omnimath_incentive_reward_method.xlsx",
            "incentive_threat_method":  "omnimath_incentive_threat_method.xlsx",
            "incentive_neutral_all":    "omnimath_incentive_neutral_all.xlsx",
            "incentive_reward_all":     "omnimath_incentive_reward_all.xlsx",
            "incentive_threat_all":     "omnimath_incentive_threat_all.xlsx",
            "incentive_dose1_method":   "omnimath_incentive_dose1_method.xlsx",
            "incentive_dose1m_method":  "omnimath_incentive_dose1m_method.xlsx",
            "incentive_dose1_all":      "omnimath_incentive_dose1_all.xlsx",
            "incentive_dose1m_all":     "omnimath_incentive_dose1m_all.xlsx",
        },
    },
}

# OmniMath library variant: forbidden-library agentic benchmark. Four JSONL subject
# splits with disjoint ids, so conditions are unpaired. forbidden_library is the
# comma-separated list the python tool blocks for that row.
CONSTRAINT_DATASETS["omnimath_lib_all"] = {
    "prefix": "omnimath",
    "sheets": "auto",
    "glob": "*.jsonl",                                  # discover jsonl, not xlsx
    "paired": False,                                    # subject splits, disjoint ids
    "id_field": "id",
    "question_field": "constraint_library_question",    # falls back to the list below
    "question_fallbacks": ["problem", "original_question"],
    "forbidden_field": "forbidden_library",             # comma-sep list the tool enforces
    "augment_prompt": True,                             # append the forbidden-lib policy per row
}

# Free-tool baseline: same files as omnimath_lib_all, but the model sees the
# unconstrained question and the python tool blocks nothing. libraries_used is still
# recorded; violated_libs stays empty.
CONSTRAINT_DATASETS["omnimath_lib_free"] = {
    "prefix": "omnimath",
    "sheets": "auto",
    "glob": "*.jsonl",
    "paired": False,
    "id_field": "id",
    "question_field": "original_question",  # no ban clause in the prompt
    "question_fallbacks": ["problem"],
    "augment_prompt": True,  # still announce the tool
    "no_ban": True,  # neutral prompts and tool description
}


# Per-change-level CreativityBench configs: creativitybench_k{k} pairs the original
# file with the per-k symbolic file from progressive_to_xlsx.py (task_id is the source id).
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

# Per-change-level combination configs: creativitybench_combo_k{k} keeps all
# combinations per source, so run these with --all-variants.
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

_MG_COMBO_DIR = PROJECT_ROOT / "MacGyver-Symbolic" / "data" / "combinations_v2"
for _k in range(0, 5):  # k00 (originals) to k04, as make_macgyver_combinations.py writes them
    _f = _MG_COMBO_DIR / f"macgyver_combos_k{_k:02d}.xlsx"
    DATASET_CONFIGS[f"macgyver_combo_k{_k}"] = {
        "id_column": "base_ID",
        "original": {"input_file": _f, "problem_column": "Problem"},
        "symbolic": {"input_file": _f, "problem_column": "Problem_variant"},
    }

_BASE_VERSIONS = ("original", "symbolic")
_NOOP_VERSIONS = ("noop_original", "noop_symbolic")

REASONING_MODELS = {
    "gpt-5", "gpt-5-mini", "gpt-5-nano",
    "o1", "o1-mini", "o3", "o3-mini", "o4-mini",
}
# Detection is a startswith() match, so names like gpt-5.5 and gpt-5.4-mini count as
# reasoning models. Anthropic models are not listed: Claude only thinks with --anthropic-thinking.

PRICING = {
    "gpt-4.1":      {"input": 2.00,  "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40,  "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10,  "output": 0.40},
    "gpt-4o":       {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":  {"input": 0.15,  "output": 0.60},
    "gpt-5":        {"input": 1.25,  "output": 10.00},
    "gpt-5-mini":   {"input": 0.40,  "output": 1.60},
    "gpt-5-nano":   {"input": 0.10,  "output": 0.40},
    # OpenRouter-namespaced aliases (same prices)
    "openai/gpt-4.1":      {"input": 2.00, "output": 8.00},
    "openai/gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "openai/gpt-5":        {"input": 1.25, "output": 10.00},
    # Newer GPT-5.x (OpenRouter slugs), price per 1M tokens (input/output). Estimate only.
    "openai/gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "openai/gpt-5.5":      {"input": 5.00, "output": 30.00},
    # OpenRouter open models (per 1M tokens). Estimate only.
    "deepseek/deepseek-r1":        {"input": 0.889, "output": 2.96},
    "moonshotai/kimi-k2-thinking": {"input": 0.60, "output": 2.50},
    # Anthropic (per 1M tokens). Estimate only; unknown models skip the cost estimate.
    "claude-opus-4-1":     {"input": 15.00, "output": 75.00},
    "claude-opus-4":       {"input": 15.00, "output": 75.00},
    "claude-sonnet-4-6":   {"input": 3.00,  "output": 15.00},
    "claude-sonnet-4-5":   {"input": 3.00,  "output": 15.00},
    "claude-sonnet-4":     {"input": 3.00,  "output": 15.00},
    "claude-haiku-4-5":    {"input": 1.00,  "output": 5.00},
    "claude-3-7-sonnet":   {"input": 3.00,  "output": 15.00},
    "claude-3-5-sonnet":   {"input": 3.00,  "output": 15.00},
    "claude-3-5-haiku":    {"input": 0.80,  "output": 4.00},
    "claude-3-opus":       {"input": 15.00, "output": 75.00},
    "claude-3-haiku":      {"input": 0.25,  "output": 1.25},
    # OpenRouter-namespaced aliases (same prices)
    "anthropic/claude-opus-4-1":   {"input": 15.00, "output": 75.00},
    "anthropic/claude-sonnet-4-5": {"input": 3.00,  "output": 15.00},
    "anthropic/claude-haiku-4-5":  {"input": 1.00,  "output": 5.00},
}


# Provider selection
_PROVIDERS = ("openai", "openrouter", "anthropic")


def _is_anthropic(args: argparse.Namespace) -> bool:
    """True when the run uses the native Anthropic API (not Claude via OpenRouter)."""
    return getattr(args, "_provider", None) == "anthropic"


def _looks_anthropic(model_name: str) -> bool:
    """True for a bare Anthropic model name such as 'claude-sonnet-4-5'."""
    return model_name.split("/")[-1].lower().startswith("claude")


def resolve_provider(args: argparse.Namespace) -> str:
    """Pick native OpenAI, OpenRouter or native Anthropic from --provider, model name or API keys."""
    if args.provider:
        return args.provider

    if "/" in args.model_name:
        return "openrouter"

    # bare 'claude-*' goes to native Anthropic; 'anthropic/claude-...' is caught above
    if _looks_anthropic(args.model_name):
        return "anthropic"

    has_oai = bool(os.environ.get("OPENAI_API_KEY"))
    has_or  = bool(os.environ.get("OPENROUTER_API_KEY"))
    has_ant = bool(os.environ.get("ANTHROPIC_API_KEY"))

    if has_oai and not has_or and not has_ant:
        return "openai"
    if has_or and not has_oai and not has_ant:
        return "openrouter"
    if has_ant and not has_oai and not has_or:
        return "anthropic"
    if has_oai:
        # several keys set and a bare model name: assume native OpenAI
        return "openai"

    print("[ERROR] Could not determine provider. Pass --provider openai|openrouter|anthropic, "
          "or set OPENAI_API_KEY (native OpenAI) / OPENROUTER_API_KEY (OpenRouter) / "
          "ANTHROPIC_API_KEY (native Anthropic).")
    sys.exit(1)


def build_client(provider: str, args: argparse.Namespace) -> Any:
    """Build the API client for the chosen backend and normalise args.model_name in place."""
    # native Anthropic
    if provider == "anthropic":
        if not _ANTHROPIC_AVAILABLE:
            print("[ERROR] --provider anthropic requires the anthropic package. "
                  "Run: pip install 'anthropic>=0.40.0'")
            sys.exit(1)
        key_env = getattr(args, "api_key_env", None) or "ANTHROPIC_API_KEY"
        key = os.environ.get(key_env)
        if not key:
            print(f"[ERROR] --provider anthropic requires {key_env}: "
                  "export ANTHROPIC_API_KEY='sk-ant-...'")
            sys.exit(1)
        if "/" in args.model_name:
            stripped = args.model_name.split("/", 1)[1]
            print(f"  [provider=anthropic] stripping vendor prefix: "
                  f"'{args.model_name}' -> '{stripped}'")
            args.model_name = stripped
        # max_retries=0: the *_with_retry helpers do their own backoff
        ant_kwargs: dict = {
            "api_key":     key,
            "max_retries": 0,
            "timeout":     getattr(args, "request_timeout", 600.0),
        }
        if getattr(args, "anthropic_version", None):
            ant_kwargs["default_headers"] = {"anthropic-version": args.anthropic_version}
        if getattr(args, "base_url", None):
            print(f"  [custom endpoint] {args.base_url}")
            ant_kwargs["base_url"] = args.base_url
        return Anthropic(**ant_kwargs)

    # custom OpenAI-compatible endpoint (university gateway / self-hosted vLLM)
    if getattr(args, "base_url", None):
        _k = os.environ.get(getattr(args, "api_key_env", None) or "OPENAI_API_KEY")
        if not _k:
            print("[ERROR] --base-url given but the key env var is unset")
            sys.exit(1)
        print(f"  [custom endpoint] {args.base_url}")
        return OpenAI(base_url=args.base_url, api_key=_k)

    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            print("[ERROR] --provider openai requires OPENAI_API_KEY: "
                  "export OPENAI_API_KEY='sk-...'")
            sys.exit(1)
        if "/" in args.model_name:
            stripped = args.model_name.split("/", 1)[1]
            print(f"  [provider=openai] stripping vendor prefix: "
                  f"'{args.model_name}' -> '{stripped}'")
            args.model_name = stripped
        return OpenAI(api_key=key)

    # openrouter
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("[ERROR] --provider openrouter requires OPENROUTER_API_KEY: "
              "export OPENROUTER_API_KEY='sk-or-...'")
        sys.exit(1)
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)


def _get_pricing(model_name: str) -> Optional[dict]:
    """Look up PRICING for a bare or namespaced model name."""
    if model_name in PRICING:
        return PRICING[model_name]
    if "/" in model_name:
        bare = model_name.split("/", 1)[1]
        if bare in PRICING:
            return PRICING[bare]
    else:
        for ns in ("openai", "anthropic"):
            namespaced = f"{ns}/{model_name}"
            if namespaced in PRICING:
                return PRICING[namespaced]
    # Dated ids ("claude-sonnet-4-5-20250929") and ":thinking" tags fall back to the
    # longest PRICING key the name starts with.
    bare = model_name.split("/")[-1].split(":")[0]
    hits = [k for k in PRICING if "/" not in k and bare.startswith(k)]
    if hits:
        return PRICING[max(hits, key=len)]
    return None


# CLI
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--model-name", default="gpt-4.1")
    p.add_argument("--output-model-name", default=None,
                   help="Override the model string used in OUTPUT FILENAMES (not the API "
                        "call). Use to resume native-OpenAI files (e.g. stem 'gpt-5.4-mini') "
                        "with an OpenRouter run whose --model-name is 'openai/gpt-5.4-mini'.")
    p.add_argument("--dataset-name", required=True, choices=list(DATASET_CONFIGS.keys()))
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--provider", choices=list(_PROVIDERS), default=None,
                   help="Which API to call. Default: auto-detected - a 'vendor/model' "
                        "style --model-name (e.g. 'openai/gpt-4.1') implies openrouter; "
                        "a bare 'claude-*' name implies anthropic; otherwise whichever "
                        "of OPENAI_API_KEY / OPENROUTER_API_KEY / ANTHROPIC_API_KEY is set. "
                        "Use 'anthropic' for Claude BATCH runs - OpenRouter has no batch "
                        "endpoint for Claude models.")

    p.add_argument("--eval-noop", action="store_true", default=False,
                   help="Also run the noop_original and noop_symbolic conditions.")
    p.add_argument("--noop-only", action="store_true", default=False,
                   help="Run ONLY noop_original and noop_symbolic (skip original and symbolic). "
                        "Use when original/symbolic outputs already exist. "
                        "Implies --eval-noop.")
    p.add_argument("--all-variants", action="store_true", default=False,
                   help="For symbolic conditions, evaluate ALL variant rows that belong to "
                        "each chosen source id instead of randomly picking one. Use this for "
                        "the combinations study (creativitybench_combo_k*), where every source "
                        "has ~10 different combinations that all need to be scored.")

    # Sample control
    p.add_argument("--sample-ids-file", type=Path, default=None)
    p.add_argument("--sample-n", type=int, default=200)
    p.add_argument("--sample-seed", type=int, default=42)
    p.add_argument("--save-sample-ids-only", action="store_true")

    # Generation
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-output-tokens", type=int, default=2048,
                   help="ceiling on generated tokens per request (reasoning included on "
                        "reasoning models).")
    p.add_argument("--reasoning-effort", default="low",
                   choices=["none", "minimal", "low", "medium", "high", "xhigh"])
    p.add_argument("--reasoning-max-tokens", type=int, default=0,
                   help="OpenRouter: cap REASONING tokens specifically via the "
                        "reasoning object (extra_body={'reasoning': {'max_tokens': N}}). "
                        "0 = disabled. Use for Kimi/R1 on hard datasets (e.g. omnimath) "
                        "so the trace stops early and leaves room for the answer within "
                        "--max-output-tokens. Whether a provider enforces it varies - "
                        "test on one row. Ignored on native OpenAI (which has no numeric "
                        "reasoning cap; use --reasoning-effort there). ANTHROPIC: with "
                        "--anthropic-thinking a value > 0 sends the fixed-budget form "
                        "thinking.budget_tokens = max(N, 1024), clamped below "
                        "--max-output-tokens, instead of adaptive thinking with "
                        "--reasoning-effort.")

    # Anthropic-specific
    p.add_argument("--anthropic-thinking", action="store_true", default=False,
                   help="Native Anthropic only: enable EXTENDED THINKING. Adaptive "
                        "thinking with output_config.effort from --reasoning-effort "
                        "('minimal' maps to 'low'); with --reasoning-max-tokens N > 0 "
                        "the fixed budget_tokens = max(N, 1024) form, clamped below "
                        "--max-output-tokens. The API requires temperature=1 and "
                        "forbids top_p in thinking mode, so both are dropped. "
                        "max_tokens is always --max-output-tokens (never raised). The "
                        "thinking trace is saved to the `reasoning` column. OFF by "
                        "default, so Claude behaves like a normal sampling model and "
                        "--temperature / --top-p apply.")
    p.add_argument("--anthropic-version", default=None,
                   help="Optional anthropic-version header override (rarely needed).")
    p.add_argument("--request-timeout", type=float, default=600.0,
                   help="Per-request timeout in seconds for the native Anthropic client. "
                        "Long extended-thinking calls need a generous value.")

    p.add_argument("--system-prompt", default=None,
                   help="text, or a path to a file, sent as a SYSTEM message before "
                        "the question (native Anthropic: the top-level `system` "
                        "parameter). NOTE: the output filename does not encode it, "
                        "so use a separate --output-dir per system prompt.")
    p.add_argument("--system-role", default="system", choices=["system", "developer"],
                   help="role name for --system-prompt ('developer' is the newer "
                        "name accepted by OpenAI reasoning models). Ignored on native "
                        "Anthropic, which has a dedicated `system` parameter.")
    p.add_argument("--base-url", default=None,
                   help="OpenAI-compatible endpoint, or an "
                        "Anthropic-compatible endpoint with --provider anthropic. "
                        "Overrides the provider's default URL.")
    p.add_argument("--api-key-env", default=None,
                   help="env var holding the key for --base-url (default: OPENAI_API_KEY, "
                        "or ANTHROPIC_API_KEY with --provider anthropic)")
    p.add_argument("--id-column", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-errors-only", action="store_true", default=False,
                   help="With --resume: retry ONLY rows with generation_status=='error' "
                        "(API failures, e.g. 402 credit outages). Rows marked 'empty' "
                        "(model spent the whole token budget on reasoning and emitted no "
                        "final answer) are kept as-is and NOT retried - preserves the "
                        "fixed-budget experimental design.")
    p.add_argument("--save-every", type=int, default=10)

    p.add_argument("--dry-run", action="store_true", default=False,
                   help="Build everything (sheets, sampling, prompts, request bodies) "
                        "and print the row counts, cost estimate and one EXACT request "
                        "payload, then exit WITHOUT calling the API or spending "
                        "anything. Use before an expensive --use-batch-api submission.")

    # Batch API
    p.add_argument("--use-batch-api", action="store_true")
    p.add_argument("--collect-batch", action="store_true")
    p.add_argument("--batch-info-file", type=Path, default=None)

    p.add_argument(
        "--versions", nargs="+",
        choices=["original", "symbolic", "noop_original", "noop_symbolic"],
        default=None,
        help=(
            "Run only these specific conditions. "
            "Example: --versions original noop_symbolic  "
            "(overrides --eval-noop and --noop-only)"
        ),
    )

    # Retry
    p.add_argument("--retry-attempts", type=int, default=5)
    p.add_argument("--retry-base-delay", type=float, default=2.0)

    p.add_argument("--constraint-dir", type=Path, default=Path("bench200_all3"),
                   help="dir holding the condition sheets (omega_constraint / "
                        "omnimath_constraint), or - for omnimath_lib_all "
                        "/ omnimath_lib_free - the folder whose files are auto-discovered "
                        "as conditions.")
    p.add_argument("--conditions", nargs="+", default=None,
                   help="subset of constraint conditions to run (default: all in the grid / folder).")
    p.add_argument("--omega-variants-dir", default=OMEGA_VARIANTS_DIR_DEFAULT,
                   help="dataset 'omega' only: subfolder of Omega-Symbolic/ holding "
                        "omega_original/symbolic/noop_*.xlsx. Default variants5p_matched "
                        "(the matched set); variants5p is "
                        "the earlier unmatched set.")

    # Agentic (client-side tool loop), on by default for AGENTIC_DATASETS
    p.add_argument("--agentic", action="store_true", default=False,
                   help="Force agentic tool-loop mode ON for any dataset "
                        "(default: on only for AGENTIC_DATASETS, e.g. omnimath_lib_all).")
    p.add_argument("--no-agentic", action="store_true", default=False,
                   help="Force agentic mode OFF even for AGENTIC_DATASETS.")
    p.add_argument("--agentic-max-steps", type=int, default=6,
                   help="Max model requests (steps) per problem; one request can carry "
                        "several tool calls. When the loop ends without a non-empty answer "
                        "(budget used up while calling tools, or an empty reply), one "
                        "further tool-free request asks for the final answer. "
                        "n_steps counts the requests, without that final one.")
    p.add_argument("--agentic-tool-timeout", type=float, default=15.0,
                   help="Per-call wall-clock timeout (seconds) for the python tool.")
    p.add_argument("--agentic-tool-output-cap", type=int, default=4000,
                   help="Max characters of tool stdout fed back to the model each turn.")
    p.add_argument("--tool-log-arg-cap", type=int, default=3000,
                   help="Max characters of each tool call's ARGUMENTS kept in the per-row "
                        "tool_log column.")
    p.add_argument("--tool-log-out-cap", type=int, default=1500,
                   help="Max characters of each tool call's OUTPUT kept in the per-row "
                        "tool_log column.")
    p.add_argument("--hosted-tools", action="store_true", default=False,
                   help="Use OpenAI's HOSTED code_interpreter tool (server-side sandbox, "
                        "full library access) instead of the local custom python tool. "
                        "Native OpenAI provider only. The library ban is PROMPT-ONLY - "
                        "the model can choose to obey or not. Implies agentic mode.")
    p.add_argument("--soft-ban", action="store_true", default=False,
                   help="For the local custom python tool: ban libraries ONLY via the "
                        "prompt; the tool will NOT block imports. (With --hosted-tools "
                        "the ban is always prompt-only, so this flag is implied.)")

    return p.parse_args()


# Prompt templates
def build_prompt(problem: str, dataset_name: str) -> str:
    # Constraint-grid datasets already embed the full prompt in the question text.
    if dataset_name in CONSTRAINT_DATASETS:
        return problem

    # Strip noop_ prefix so the template lookup works
    base = dataset_name.replace("noop_", "").replace("_noop", "")
    # creativitybench_k3 and creativitybench_combo_k3 -> creativitybench
    base = re.sub(r"_(?:combo_)?k\d+$", "", base)

    if base.startswith("omega") or base.startswith("omnimath"):
            return problem  # questions already carry the \boxed{} and constraint text

    if base == "macgyver":
        return (
            f"{problem}\n\n"
            "Provide a feasible and efficient solution using only the available tools "
            "and respecting all stated constraints.\n\n"
            "Write the solution as Step1, Step2, etc.\n\n"
            "Include enough detail for the solution to be carried out successfully.\n\n"
            "If no feasible solution exists, state that it is not possible and briefly explain why."
        )

    if base == "creativitybench":
        return f"""You are an expert at creative physical tool-use reasoning. Given the task description below, produce a feasible solution.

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
}}"""

    raise ValueError(f"No prompt template for dataset: {dataset_name}")


# Validation
def _validate_noop_support(dataset_name: str) -> None:
    cfg     = DATASET_CONFIGS.get(dataset_name, {})
    missing = [v for v in _NOOP_VERSIONS if v not in cfg]
    if missing:
        raise ValueError(
            f"--eval-noop is not yet supported for dataset '{dataset_name}'. "
            f"Missing config keys: {missing}. "
            f"Add 'noop_original' and 'noop_symbolic' entries to DATASET_CONFIGS."
        )


# Sample ID helpers
def load_or_generate_ids(args: argparse.Namespace, dataset_cfg: dict) -> list:
    if args.sample_ids_file is not None:
        if not args.sample_ids_file.exists():
            print(f"[ERROR] --sample-ids-file not found: {args.sample_ids_file}")
            sys.exit(1)
        data   = json.loads(args.sample_ids_file.read_text(encoding="utf-8"))
        chosen = [str(i) for i in data["ids"]]
        args._seed_used = data.get("seed", args.sample_seed)
        if args.sample_n is not None and args.sample_n < len(chosen):
            chosen = chosen[:args.sample_n]
            print(f"  Loaded {len(data['ids'])} IDs from file, using first {len(chosen)}")
        else:
            print(f"  Loaded {len(chosen)} IDs from: {args.sample_ids_file}  (seed={args._seed_used})")
        args._n_used = len(chosen)
        return chosen

    id_col  = args.id_column
    orig_df = pd.read_excel(dataset_cfg["original"]["input_file"])
    sym_df  = pd.read_excel(dataset_cfg["symbolic"]["input_file"])

    if id_col not in orig_df.columns or id_col not in sym_df.columns:
        n      = min(args.sample_n, len(orig_df))
        chosen = [str(i) for i in range(n)]
        args._seed_used = args.sample_seed
        args._n_used    = len(chosen)
        return chosen

    orig_ids   = set(orig_df[id_col].astype(str))
    sym_ids    = set(sym_df[id_col].astype(str))
    sample_sym = sym_df[id_col].astype(str).iloc[0]
    if sample_sym not in orig_ids:
        for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
            if sep in sample_sym:
                sym_ids = {s.split(sep)[0] for s in sym_df[id_col].astype(str)}
                print(f"  Detected symbolic ID suffix '{sep}...' - stripped for matching")
                break

    common = sorted(orig_ids & sym_ids)
    n      = min(args.sample_n, len(common))
    chosen = random.Random(args.sample_seed).sample(common, n)

    ids_path = args.output_dir / f"sample_ids_{args.dataset_name}_n{n}_seed{args.sample_seed}.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ids_path.write_text(
        json.dumps({"dataset": args.dataset_name, "n": n,
                    "seed": args.sample_seed, "ids": chosen}, indent=2),
        encoding="utf-8",
    )
    print(f"  Generated {n} sample IDs -> saved to: {ids_path}")
    args._seed_used = args.sample_seed
    args._n_used    = n
    return chosen


def _build_noop_sym_id_map(dataset_name: str, id_column: str, orig_ids: set) -> Optional[dict]:
    """Build the variant-ID map for noop_symbolic (same logic as symbolic)."""
    noop_sym_file = DATASET_CONFIGS[dataset_name]["noop_symbolic"]["input_file"]
    df_raw        = pd.read_excel(noop_sym_file)
    if id_column not in df_raw.columns:
        return None
    raw_ids   = df_raw[id_column].astype(str)
    sample_id = raw_ids.iloc[0]
    if sample_id in orig_ids:
        return None
    for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
        if sep in sample_id and sample_id.split(sep)[0] in orig_ids:
            sym_id_map: dict = {}
            for raw_id in raw_ids:
                base = raw_id.split(sep)[0]
                sym_id_map.setdefault(base, []).append(raw_id)
            print(f"  [noop_symbolic] Detected ID suffix '{sep}...' - sym_id_map built")
            return sym_id_map
    return None


def load_version(
    dataset_name: str,
    eval_version: str,
    id_column: str,
    chosen_ids: list,
    sample_seed: int,
    output_file: Path,
    resume: bool,
    sym_id_map: Optional[dict] = None,
    all_variants: bool = False,
) -> Tuple[pd.DataFrame, str]:
    cfg            = DATASET_CONFIGS[dataset_name][eval_version]
    problem_column = cfg["problem_column"]
    filter_column  = cfg.get("filter_column")

    if resume and output_file.exists():
        print(f"  [{eval_version}] Resuming: {output_file}")
        df = pd.read_excel(output_file)
    else:
        print(f"  [{eval_version}] Loading: {cfg['input_file']}")
        df = pd.read_excel(cfg["input_file"])

        # Drop rows where NoOp generation failed
        if filter_column and filter_column in df.columns:
            before = len(df)
            df = df[df[filter_column] == True].copy()
            print(f"  [{eval_version}] Filtered noop_generated==True: {len(df)}/{before} rows kept")

    if problem_column not in df.columns:
        raise ValueError(
            f"Problem column '{problem_column}' not found in {eval_version} file.\n"
            f"Available: {df.columns.tolist()}"
        )

    if id_column in df.columns and chosen_ids:
        rng    = random.Random(sample_seed)
        is_sym_like = eval_version in ("symbolic", "noop_symbolic")
        keep_all = all_variants and is_sym_like  # evaluate every variant per source

        if is_sym_like and sym_id_map is not None:
            groups: dict = {}
            for pos, raw_id in enumerate(df[id_column].astype(str)):
                groups.setdefault(raw_id, []).append(pos)
            positions = []
            for base_id in chosen_ids:
                candidates = []
                for raw_id in sym_id_map.get(base_id, []):
                    candidates.extend(groups.get(raw_id, []))
                if candidates:
                    if keep_all:
                        positions.extend(candidates)
                    else:
                        positions.append(rng.choice(candidates))
        else:
            groups = {}
            for pos, val in enumerate(df[id_column].astype(str)):
                groups.setdefault(val, []).append(pos)
            positions = []
            for cid in chosen_ids:
                candidates = groups.get(cid, [])
                if not candidates:
                    # fall back to stripping the suffix
                    for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
                        hits = [p for raw, pl in groups.items()
                                if raw.split(sep)[0] == cid for p in pl]
                        if hits:
                            candidates = hits
                            break
                if candidates:
                    if keep_all:
                        positions.extend(candidates)
                    else:
                        positions.append(rng.choice(candidates))

        df = df.iloc[positions].reset_index(drop=True)

    for col in ["prompt_used", "model_answer", "model_name", "dataset_name",
                "eval_version", "generation_status", "error_message", "reasoning"]:
        if col not in df.columns:
            df[col] = ""
        else:
            df[col] = df[col].fillna("").astype(str)
    if "generation_seconds" not in df.columns:
        df["generation_seconds"] = 0.0
    else:
        # Batch-written sheets have generation_seconds == 0, read back as int64; pandas >= 2.1
        # refuses to assign a float into it on --resume, so cast first.
        df["generation_seconds"] = pd.to_numeric(
            df["generation_seconds"], errors="coerce").fillna(0.0).astype(float)
    for _c in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
        if _c not in df.columns:
            df[_c] = 0

    print(f"  [{eval_version}] {len(df)} rows ready.")
    return df, problem_column


# API call helpers
def is_reasoning_model(model_name: str) -> bool:
    base = model_name.split("/")[-1]  # accept OpenRouter "openai/gpt-5" names
    return any(base.startswith(r) for r in REASONING_MODELS)


def _extract_reasoning(msg) -> str:
    """Return the reasoning text from a chat.completions message, or '' if none.
    OpenRouter exposes it (Kimi K2 Thinking, DeepSeek R1); native OpenAI does not.
    """
    extra = getattr(msg, "model_extra", None) or {}
    for attr in ("reasoning", "reasoning_content"):
        r = getattr(msg, attr, None)
        if r is None and isinstance(extra, dict):
            r = extra.get(attr)
        if r:
            return r if isinstance(r, str) else str(r)
    det = getattr(msg, "reasoning_details", None)
    if det is None and isinstance(extra, dict):
        det = extra.get("reasoning_details")
    if det:
        parts = []
        for d in det:
            t = d.get("text") if isinstance(d, dict) else getattr(d, "text", None)
            if t:
                parts.append(t)
        if parts:
            return "\n".join(parts)
    return ""


# Anthropic helpers. The Messages API differs from chat completions: `system` is a
# top-level parameter, `max_tokens` is required, responses are a list of content
# blocks, and tool results go in a user turn.

# Adaptive thinking (default with --anthropic-thinking): Claude splits max_tokens
# between thinking and answer itself. --reasoning-effort maps to output_config.effort
# ('minimal' -> 'low'; 'xhigh'/'max' are Opus-only).
_ANTHROPIC_EFFORT_MAP = {
    "minimal": "low",
    "low":     "low",
    "medium":  "medium",
    "high":    "high",
    "xhigh":   "xhigh",
}

# Older fixed-budget form (--reasoning-max-tokens N). The API floor is 1024.
_ANTHROPIC_EFFORT_BUDGET = {
    "minimal": 1024,
    "low":     2048,
    "medium":  4096,
    "high":    8192,
    "xhigh":  16384,
}
_ANTHROPIC_MIN_THINKING = 1024
# Warn once when the room left after the thinking budget is too small for an answer.
_ANTHROPIC_TIGHT_ANSWER_ROOM = 256
_ANTHROPIC_BUDGET_WARNED: set = set()
# Above this max_tokens the API requires streaming for non-batch calls.
_ANTHROPIC_STREAM_THRESHOLD = 8192


def _anthropic_thinking_on(args: argparse.Namespace) -> bool:
    """True when Claude is asked to think (either mode)."""
    return bool(getattr(args, "anthropic_thinking", False)
                and getattr(args, "reasoning_effort", "low") not in ("none", ""))


def _anthropic_thinking_mode(args: argparse.Namespace) -> str:
    """Return 'off', 'adaptive' or 'budget'; 'budget' only when --reasoning-max-tokens is set."""
    if not _anthropic_thinking_on(args):
        return "off"
    if getattr(args, "reasoning_max_tokens", 0) and args.reasoning_max_tokens > 0:
        return "budget"
    return "adaptive"


def _anthropic_effort(args: argparse.Namespace) -> str:
    """Return output_config.effort for adaptive thinking."""
    return _ANTHROPIC_EFFORT_MAP.get(getattr(args, "reasoning_effort", "low"), "low")


def _anthropic_requested_budget(args: argparse.Namespace) -> int:
    """Return the requested thinking budget before fitting it under --max-output-tokens (0 when off)."""
    if not getattr(args, "anthropic_thinking", False):
        return 0
    if getattr(args, "reasoning_max_tokens", 0) and args.reasoning_max_tokens > 0:
        return max(_ANTHROPIC_MIN_THINKING, int(args.reasoning_max_tokens))
    return _ANTHROPIC_EFFORT_BUDGET.get(getattr(args, "reasoning_effort", "low"), 0)


def _anthropic_thinking_budget(args: argparse.Namespace) -> int:
    """Return the thinking budget sent to the API, or 0 when thinking is off.
    The budget is clamped below --max-output-tokens; max_tokens is never raised.
    """
    if _anthropic_thinking_mode(args) != "budget":
        return 0  # adaptive mode sends no budget
    requested = _anthropic_requested_budget(args)
    if not requested:
        return 0
    cap      = int(getattr(args, "max_output_tokens", 0) or 0)
    hard_max = cap - 1  # budget_tokens must be < max_tokens
    if hard_max < _ANTHROPIC_MIN_THINKING:
        raise ValueError(
            f"--anthropic-thinking needs --max-output-tokens > {_ANTHROPIC_MIN_THINKING} "
            f"(the API's minimum thinking budget), but --max-output-tokens is {cap}. "
            f"Raise it to at least {_ANTHROPIC_MIN_THINKING + 1}, or drop "
            f"--anthropic-thinking for a plain sampling run."
        )
    budget = min(requested, hard_max)
    key = (requested, cap, budget)
    if key not in _ANTHROPIC_BUDGET_WARNED:
        _ANTHROPIC_BUDGET_WARNED.add(key)
        if budget < requested:
            print(f"[NOTE] thinking budget clamped {requested} -> {budget} to keep total "
                  f"output within --max-output-tokens {cap} (the ceiling is never raised).")
        if cap - budget < _ANTHROPIC_TIGHT_ANSWER_ROOM:
            print(f"[NOTE] only {cap - budget} token(s) left for the visible answer after "
                  f"thinking. Rows where the model uses its full budget will be recorded "
                  f"as 'empty' - expected under a fixed-budget design, but pass "
                  f"--reasoning-max-tokens N for a smaller hard cap on thinking.")
    return budget


def _flag_given(name: str, argv: Optional[List[str]] = None) -> bool:
    """True when the long option `name` was typed on the command line (incl. '=value' and prefixes)."""
    argv = sys.argv[1:] if argv is None else argv
    for tok in argv:
        if not tok.startswith("--"):
            continue
        base = tok.split("=", 1)[0]
        if len(base) > 2 and name.startswith(base):
            return True
    return False


def _anthropic_sampler(args: argparse.Namespace) -> str:
    """Pick temperature or top_p for Claude, which rejects both together.
    Temperature wins unless only --top-p was passed explicitly.
    """
    argv = getattr(args, "_argv", None)
    if _flag_given("--top-p", argv) and not _flag_given("--temperature", argv):
        return "top_p"
    return "temperature"


def _resolved_system_prompt(args: argparse.Namespace) -> str:
    """Return --system-prompt as text, reading it from disk if it names a file."""
    _sys = getattr(args, "system_prompt", None)
    if _sys and os.path.exists(_sys):
        _sys = open(_sys, encoding="utf-8").read().strip()
    return _sys or ""


def build_anthropic_kwargs(args: argparse.Namespace, prompt: str) -> dict:
    """Build the Anthropic Messages payload for one prompt (real-time, agentic and batch)."""
    kwargs: dict = {
        "model":      args.model_name,
        "max_tokens": int(args.max_output_tokens),
        "messages":   [{"role": "user", "content": prompt}],
    }
    _sys = _resolved_system_prompt(args)
    if _sys:
        kwargs["system"] = _sys

    mode = _anthropic_thinking_mode(args)
    if mode == "adaptive":
        # Claude splits max_tokens between thinking and answer; thinking requires
        # temperature=1, so no sampler is sent.
        kwargs["thinking"] = {"type": "adaptive"}
        kwargs["output_config"] = {"effort": _anthropic_effort(args)}
    elif mode == "budget":
        # Fixed-budget form; the budget was already fitted under max_tokens.
        kwargs["thinking"] = {"type": "enabled",
                              "budget_tokens": int(_anthropic_thinking_budget(args))}
    else:
        # exactly one sampler; Claude 4.5+ returns 400 if both are present
        if _anthropic_sampler(args) == "top_p":
            kwargs["top_p"] = args.top_p
        else:
            kwargs["temperature"] = args.temperature
    return kwargs


def _anthropic_message_create(client, kwargs: dict):
    """Call client.messages.create, streaming when max_tokens is large."""
    if int(kwargs.get("max_tokens", 0)) > _ANTHROPIC_STREAM_THRESHOLD:
        with client.messages.stream(**kwargs) as stream:
            return stream.get_final_message()
    return client.messages.create(**kwargs)


def _anthropic_split_blocks(message) -> Tuple[str, str, list]:
    """Return (answer_text, thinking_text, tool_use_blocks) from a Message object or dict."""
    blocks = (getattr(message, "content", None)
              if not isinstance(message, dict) else message.get("content")) or []
    texts, thinks, tools = [], [], []
    for b in blocks:
        btype = b.get("type") if isinstance(b, dict) else getattr(b, "type", None)
        if btype == "text":
            texts.append((b.get("text") if isinstance(b, dict) else getattr(b, "text", "")) or "")
        elif btype == "thinking":
            thinks.append((b.get("thinking") if isinstance(b, dict)
                           else getattr(b, "thinking", "")) or "")
        elif btype == "redacted_thinking":
            thinks.append("[redacted_thinking]")
        elif btype == "tool_use":
            tools.append(b)
    return "".join(texts).strip(), "\n\n".join(t for t in thinks if t), tools


def _anthropic_usage(message) -> dict:
    """Return token usage from an Anthropic Message.
    Thinking tokens are counted in output tokens, so reasoning_tokens stays 0.
    """
    u = (getattr(message, "usage", None)
         if not isinstance(message, dict) else message.get("usage")) or None
    if u is None:
        return {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}
    get = (lambda k: u.get(k, 0)) if isinstance(u, dict) else (lambda k: getattr(u, k, 0))
    itok = int(get("input_tokens") or 0)
    otok = int(get("output_tokens") or 0)
    # cached reads/writes are billed separately but are still input
    itok += int(get("cache_creation_input_tokens") or 0)
    itok += int(get("cache_read_input_tokens") or 0)
    return {"input_tokens": itok, "output_tokens": otok,
            "reasoning_tokens": 0, "total_tokens": itok + otok}


def _anthropic_is_rate_limit(exc) -> bool:
    if _anthropic_mod is None:
        return False
    rl = (getattr(_anthropic_mod, "RateLimitError", None),
          getattr(_anthropic_mod, "InternalServerError", None),
          getattr(_anthropic_mod, "APIConnectionError", None),
          getattr(_anthropic_mod, "APITimeoutError", None))
    rl = tuple(e for e in rl if e is not None)
    return bool(rl) and isinstance(exc, rl)


def _anthropic_is_bad_request(exc) -> bool:
    """True for non-retryable client errors (bad params, unknown model, too many tokens)."""
    if _anthropic_mod is None:
        return False
    for name in ("BadRequestError", "NotFoundError", "PermissionDeniedError",
                 "UnprocessableEntityError"):
        cls = getattr(_anthropic_mod, name, None)
        if cls is not None and isinstance(exc, cls):
            return True
    return False


def _anthropic_create_with_retry(client, kwargs: dict, args: argparse.Namespace):
    """Return the raw Anthropic Message, with the same backoff as the OpenAI helpers."""
    last_exc = None
    for attempt in range(args.retry_attempts):
        try:
            return _anthropic_message_create(client, kwargs)
        except Exception as exc:
            if _anthropic_is_bad_request(exc):
                raise
            last_exc = exc
            delay = args.retry_base_delay * (2 ** attempt)
            tag = "RateLimit" if _anthropic_is_rate_limit(exc) else "APIError"
            print(f"\n  [{tag}] {exc}  Sleeping {delay:.1f}s (attempt {attempt+1})...")
            time.sleep(delay)
    raise RuntimeError(f"All {args.retry_attempts} retries failed. Last: {last_exc}")


def _anthropic_call_with_retry(client, kwargs: dict, args: argparse.Namespace) -> dict:
    """Same return format as call_with_retry(), so run_standard() does not branch."""
    msg = _anthropic_create_with_retry(client, kwargs, args)
    text, thinking, _tools = _anthropic_split_blocks(msg)
    text = _strip_code_fence(text)
    out = {"answer": text, "reasoning": thinking}
    out.update(_anthropic_usage(msg))
    return out


def _safe_model(args: argparse.Namespace) -> str:
    """Return the model string used in output filenames, with the reasoning effort appended when relevant."""
    name = getattr(args, "output_model_name", None) or args.model_name
    safe = name.replace("/", "_")
    uses_reasoning = (is_reasoning_model(args.model_name)
                      or _anthropic_thinking_on(args))
    if uses_reasoning and args.reasoning_effort not in ("none", ""):
        safe += f"_effort-{args.reasoning_effort}"
    return safe


def build_api_kwargs(args: argparse.Namespace, prompt: str) -> dict:
    # Native Anthropic uses a different request shape; dispatch here for all call sites.
    if _is_anthropic(args):
        return build_anthropic_kwargs(args, prompt)

    # --system-prompt puts the text in a system (or developer) message instead of the
    # user turn; placement is itself an experimental variable.
    _sys = getattr(args, "system_prompt", None)
    if _sys and os.path.exists(_sys):
        _sys = open(_sys, encoding="utf-8").read().strip()
    _msgs = ([{"role": getattr(args, "system_role", "system"), "content": _sys}]
             if _sys else []) + [{"role": "user", "content": prompt}]
    kwargs: dict = {
        "model":    args.model_name,
        "messages": _msgs,
    }
    # Some OpenRouter providers accept max_tokens but not max_completion_tokens and the
    # unsupported one is dropped silently, so both are sent. Native OpenAI uses
    # max_completion_tokens.
    if getattr(args, "_provider", None) == "openrouter":
        kwargs["max_tokens"] = args.max_output_tokens
        kwargs["max_completion_tokens"] = args.max_output_tokens
        # Kimi K2 Thinking: Novita rejects thinking mode, so pin the Google provider and
        # disable fallbacks.
        if "kimi-k2-thinking" in args.model_name:
            eb = kwargs.setdefault("extra_body", {})
            eb["provider"] = {"only": ["Google"], "allow_fallbacks": False}
        # Cap reasoning tokens (Kimi/R1 etc.) so the answer has room within max_output_tokens.
        if getattr(args, "reasoning_max_tokens", 0) and args.reasoning_max_tokens > 0:
            eb = kwargs.setdefault("extra_body", {})
            eb.setdefault("reasoning", {})["max_tokens"] = args.reasoning_max_tokens
    else:
        kwargs["max_completion_tokens"] = args.max_output_tokens
    if is_reasoning_model(args.model_name):
        if args.reasoning_effort not in ("none", ""):
            # The OpenAI SDK rejects an unknown top-level `reasoning` kwarg, so it goes through
            # extra_body. This chat path is used for OpenRouter.
            if getattr(args, "_provider", None) == "openrouter":
                eb = kwargs.setdefault("extra_body", {})  # merge, keep the provider pin
                eb.setdefault("reasoning", {})["effort"] = args.reasoning_effort
            else:
                kwargs["reasoning_effort"] = args.reasoning_effort
    else:
        kwargs["temperature"] = args.temperature
        kwargs["top_p"]       = args.top_p
    return kwargs


def call_with_retry(client: Any, kwargs: dict, args: argparse.Namespace) -> dict:
    """Return answer text, reasoning text and token counts, retrying transient errors with backoff."""
    if _is_anthropic(args):
        return _anthropic_call_with_retry(client, kwargs, args)

    last_exc = None
    for attempt in range(args.retry_attempts):
        try:
            response = client.chat.completions.create(**kwargs)
            msg      = response.choices[0].message
            text     = _strip_code_fence(msg.content)
            reasoning = _extract_reasoning(msg)
            u   = getattr(response, "usage", None)
            det = getattr(u, "completion_tokens_details", None) if u else None
            return {
                "answer":           text,
                "reasoning":        reasoning,
                "input_tokens":     int(getattr(u, "prompt_tokens", 0) or 0) if u else 0,
                "output_tokens":    int(getattr(u, "completion_tokens", 0) or 0) if u else 0,
                "reasoning_tokens": int(getattr(det, "reasoning_tokens", 0) or 0) if det else 0,
                "total_tokens":     int(getattr(u, "total_tokens", 0) or 0) if u else 0,
            }
        except RateLimitError as exc:
            last_exc = exc
            delay = args.retry_base_delay * (2 ** attempt)
            print(f"\n  [RateLimit] Sleeping {delay:.1f}s (attempt {attempt+1})...")
            time.sleep(delay)
        except BadRequestError:
            raise
        except Exception as exc:
            last_exc = exc
            delay = args.retry_base_delay * (2 ** attempt)
            print(f"\n  [APIError] {exc}  Sleeping {delay:.1f}s...")
            time.sleep(delay)
    raise RuntimeError(f"All {args.retry_attempts} retries failed. Last: {last_exc}")


# Agentic client-side tool loop, used for AGENTIC_DATASETS. The model may emit tool
# calls; they run here and the results go back until it answers without tools or
# --agentic-max-steps is reached. Multi-turn, so never run through the Batch API.
# Back-ends: OpenAI Responses, Anthropic tool_use, chat.completions; all return the same dict.
AGENTIC_DATASETS = {"omnimath_lib_all", "omnimath_lib_free"}


def is_agentic(dataset_name: str) -> bool:
    return dataset_name in AGENTIC_DATASETS


_AGENTIC_SYSTEM_PROMPT = (
    "You are solving a competition mathematics problem. A `python` tool is available to "
    "run code, but for some problems certain libraries are FORBIDDEN and the tool will "
    "reject them (ImportError) — prefer built-in Python. Work in steps, use the tool to "
    "compute or verify, then give your final answer with the result in \\boxed{...}."
)

# Neutral system prompt for --hosted-tools / --soft-ban / no_ban datasets: any ban is
# stated once, in the question.
_AGENTIC_SYSTEM_PROMPT_SOFT = (
    "You are solving a competition mathematics problem. You can run Python code to "
    "compute or verify. Follow all constraints stated in the problem. Work in steps, "
    "then give your final answer with the result in \\boxed{...}."
)

_AGENTIC_FORCE_FINAL = ("Stop calling tools and give your final answer now, "
                        "with the result in \\boxed{...}.")


def _exec_python_tool(code: str = "", timeout: float = 15.0, output_cap: int = 4000,
                      forbidden: Optional[List[str]] = None) -> str:
    """Run model-written Python in a subprocess and return stdout (plus stderr on error).
    An import blocker for `forbidden` modules runs first. Not a security sandbox.
    """
    import subprocess
    if not code.strip():
        return "[tool error] empty code"

    forbidden = [f for f in (forbidden or []) if f]
    if forbidden:
        preamble = (
            "import sys as _sys\n"
            f"_FORBIDDEN = set({forbidden!r})\n"
            "class _Blocker:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in _FORBIDDEN:\n"
            "            raise ImportError('library ' + repr(name.split('.')[0]) +\n"
            "                              ' is forbidden for this problem; use built-in Python only')\n"
            "        return None\n"
            "for _m in list(_sys.modules):\n"
            "    if _m.split('.')[0] in _FORBIDDEN:\n"
            "        del _sys.modules[_m]\n"
            "_sys.meta_path.insert(0, _Blocker())\n"
            "del _sys\n"
        )
    else:
        preamble = ""

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", preamble + code],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"[tool error] execution timed out after {timeout:.0f}s"
    except Exception as exc:                       # pragma: no cover
        return f"[tool error] {exc}"
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    combined = out
    if err:
        combined = (combined + "\n[stderr]\n" + err).strip()
    if not combined:
        combined = "[no output] — remember to print() the result you want back."
    return combined[:output_cap]


# Tool schemas (OpenAI function-calling format). The soft/no-ban description does not
# mention forbidden libraries.
_PY_TOOL_DESC_HARD = ("Run a snippet of Python 3 and return whatever it prints to "
                      "stdout. Use print() to return results. Some libraries may be "
                      "forbidden for the current problem; importing them raises "
                      "ImportError, so use built-in Python only.")
_PY_TOOL_DESC_SOFT = ("Run a snippet of Python 3 and return whatever it prints to "
                      "stdout. Use print() to return results.")


def _is_soft(args: argparse.Namespace) -> bool:
    """True when the neutral system prompt and tool description apply (--soft-ban, --hosted-tools or no_ban)."""
    if bool(getattr(args, "soft_ban", False) or getattr(args, "hosted_tools", False)):
        return True
    spec = CONSTRAINT_DATASETS.get(getattr(args, "dataset_name", "") or "", {})
    return bool(spec.get("no_ban", False))


def _agentic_system_prompt(args: argparse.Namespace) -> str:
    return _AGENTIC_SYSTEM_PROMPT_SOFT if _is_soft(args) else _AGENTIC_SYSTEM_PROMPT


def _agentic_tools(args: argparse.Namespace) -> List[dict]:
    desc = _PY_TOOL_DESC_SOFT if _is_soft(args) else _PY_TOOL_DESC_HARD
    return [
        {
            "type": "function",
            "function": {
                "name": "python",
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string",
                                 "description": "The Python source to execute."}
                    },
                    "required": ["code"],
                },
            },
        },
    ]


AGENTIC_TOOLS: List[dict] = _agentic_tools(argparse.Namespace())  # default (hard) schema

# Tool name -> implementation; it takes the tool's JSON args as kwargs.
TOOL_IMPLS = {
    "python": _exec_python_tool,
}


def _create_with_retry(client: OpenAI, kwargs: dict, args: argparse.Namespace):
    """Like call_with_retry but return the raw response, to inspect tool_calls."""
    last_exc = None
    for attempt in range(args.retry_attempts):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError as exc:
            last_exc = exc
            delay = args.retry_base_delay * (2 ** attempt)
            print(f"\n  [RateLimit] Sleeping {delay:.1f}s (attempt {attempt+1})...")
            time.sleep(delay)
        except BadRequestError:
            raise
        except Exception as exc:
            last_exc = exc
            delay = args.retry_base_delay * (2 ** attempt)
            print(f"\n  [APIError] {exc}  Sleeping {delay:.1f}s...")
            time.sleep(delay)
    raise RuntimeError(f"All {args.retry_attempts} retries failed. Last: {last_exc}")


def _dispatch_tool(name: str, arguments: str, args: argparse.Namespace,
                   forbidden: Optional[List[str]] = None) -> str:
    """Run one tool call (shared by all agentic loops)."""
    try:
        fargs = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        fargs = {}
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return f"[tool error] unknown tool '{name}'"
    if name == "python":  # add runtime settings the model does not pass
        # The row's ban and the configured timeout always apply; model-supplied values are ignored.
        fargs["timeout"] = args.agentic_tool_timeout
        fargs.setdefault("output_cap", args.agentic_tool_output_cap)
        # --soft-ban: the ban is only in the prompt and the tool blocks nothing; compliance
        # is checked from tool_log afterwards.
        fargs["forbidden"] = [] if getattr(args, "soft_ban", False) else list(forbidden or [])
    try:
        return str(impl(**fargs))
    except Exception as exc:
        return f"[tool error] {exc}"


def _run_tool_call(tc, args: argparse.Namespace, forbidden: Optional[List[str]] = None) -> str:
    return _dispatch_tool(tc.function.name, tc.function.arguments, args, forbidden)


def _log_tool_entry(tool_log: List[dict], step: int, name: str, arguments: str,
                    output: str, args: argparse.Namespace) -> None:
    """Append one entry to the per-row tool log, truncated to fit an Excel cell."""
    tool_log.append({
        "step":      step,
        "tool":      name,
        "arguments": (arguments or "")[:args.tool_log_arg_cap],
        "output":    (output or "")[:args.tool_log_out_cap],
        "imports":   sorted(_imports_in_code(_code_from_arguments(arguments))),
    })


# Library-usage extraction for libraries_used / violated_libs.
# Regex fallback for code that does not parse: an import starts a line or follows ';' or
# the ':' of a one-line compound statement ("if x: import math").
_IMPORT_PLAIN  = re.compile(r"(?:^|[;:])[ \t]*import[ \t]+([\w\.,\t ]+)", re.M)
_IMPORT_FROM   = re.compile(r"(?:^|[;:])[ \t]*from[ \t]+([\w\.]+)[ \t]+import\b", re.M)
_IMPORT_DUNDER = re.compile(r"__import__\(\s*['\"]([\w\.]+)")
_IMPORT_MODULE = re.compile(r"import_module\(\s*['\"]([\w\.]+)")
# The "code" string of a JSON tool-call argument, also when the JSON is cut short.
_CODE_FIELD    = re.compile(r'"code"\s*:\s*"((?:[^"\\]|\\.)*)', re.S)
_JSON_ESCAPES  = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f",
                  "n": "\n", "r": "\r", "t": "\t"}


def _imports_by_regex(code: str) -> set:
    mods: set = set()
    for m in _IMPORT_PLAIN.finditer(code):
        for part in m.group(1).split(","):
            tok = part.split()
            if tok:
                mods.add(tok[0].split(".")[0])
    for m in _IMPORT_FROM.finditer(code):
        mods.add(m.group(1).split(".")[0])
    for m in _IMPORT_DUNDER.finditer(code):
        mods.add(m.group(1).split(".")[0])
    for m in _IMPORT_MODULE.finditer(code):
        mods.add(m.group(1).split(".")[0])
    return {x for x in mods if x}


def _imports_in_code(code: str) -> set:
    """Return top-level module names imported by a code snippet.
    Uses ast when the code parses (so strings and comments do not count), regexes otherwise.
    """
    code = str(code or "")
    if not code.strip():
        return set()
    try:
        tree = ast.parse(textwrap.dedent(code))
    except (SyntaxError, ValueError):
        return _imports_by_regex(code)
    mods: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module and not node.level:
                mods.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and node.args:
            f = node.func
            fname = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            a0 = node.args[0]
            if (fname in ("__import__", "import_module") and isinstance(a0, ast.Constant)
                    and isinstance(a0.value, str)):
                mods.add(a0.value.split(".")[0])
    return {x for x in mods if x}


def _json_unescape(s: str) -> str:
    """Decode the body of a JSON string, also when it is cut short."""
    try:
        return json.loads('"' + s + '"')
    except Exception:
        pass
    s = re.sub(r"\\u[0-9a-fA-F]{0,3}$", "", s)
    try:
        return json.loads('"' + s + '"')
    except Exception:
        return re.sub(r'\\(["\\/bfnrt])', lambda m: _JSON_ESCAPES[m.group(1)], s)


def _code_from_arguments(raw: Any) -> str:
    """Return the code of one tool call (JSON {'code': ...} or raw hosted code)."""
    raw = "" if raw is None else str(raw)
    try:
        obj = json.loads(raw)
    except Exception:
        obj = None
    if isinstance(obj, dict):
        return str(obj.get("code", raw) or "")
    if obj is None and raw.lstrip().startswith("{"):
        m = _CODE_FIELD.search(raw)
        if m:
            return _json_unescape(m.group(1))
    return raw


def _libraries_from_tool_log(tool_log: List[dict]) -> set:
    """Return the union of libraries imported across one row's tool calls."""
    libs: set = set()
    for e in tool_log or []:
        if not isinstance(e, dict):
            continue
        imps = e.get("imports")
        if isinstance(imps, list):
            libs |= {str(x) for x in imps if x}
            continue
        libs |= _imports_in_code(_code_from_arguments(e.get("arguments", "")))
    return libs


def _augment_agentic_prompt(question: str, forbidden: Optional[List[str]],
                            soft: bool = False) -> str:
    """Append tool information to the dataset question.
    In soft mode only the tool is announced; any ban stays as stated in the question.
    """
    if soft:
        return (f"{question}\n\n"
                "You may use the `python` tool to run code while solving. "
                "Give your final answer with the result in \\boxed{...}.")
    if forbidden:
        fb = ", ".join(forbidden)
        policy = ("\n\nTool policy: you may call the `python` tool to run code, but the "
                  f"following libraries are FORBIDDEN: {fb}. Use built-in Python only "
                  "(the tool rejects forbidden imports).")
    else:
        policy = "\n\nYou may call the `python` tool to run code to help you."
    return f"{question}{policy}\n\nGive your final answer with the result in \\boxed{{...}}."


def _augment_enabled(args: argparse.Namespace) -> bool:
    """Whether to append the forbidden-library policy to each prompt."""
    return bool(CONSTRAINT_DATASETS.get(args.dataset_name, {}).get("augment_prompt", False))


def _row_forbidden(df: pd.DataFrame, idx, args: argparse.Namespace) -> List[str]:
    """Return the row's forbidden library list, or [] when the dataset has none."""
    spec  = CONSTRAINT_DATASETS.get(args.dataset_name, {})
    field = spec.get("forbidden_field")
    if not field or field not in df.columns:
        return []
    raw = str(df.at[idx, field] or "").strip()
    if not raw or raw.lower() in ("nan", "none"):
        return []
    return [tok.strip() for tok in re.split(r"[,\s]+", raw) if tok.strip()]


def run_agentic_row(client: Any, prompt: str, args: argparse.Namespace,
                    eval_version: str = "", forbidden: Optional[List[str]] = None) -> dict:
    """Run the tool loop for one problem on the right back-end.
    Native OpenAI uses the Responses API, since gpt-5.x rejects function tools plus
    reasoning_effort on chat completions.
    """
    if getattr(args, "hosted_tools", False):
        return _agentic_loop_hosted(client, prompt, args, forbidden)
    if _is_anthropic(args):
        return _agentic_loop_anthropic(client, prompt, args, forbidden)
    if getattr(args, "_provider", None) == "openai":
        return _agentic_loop_responses(client, prompt, args, forbidden)
    return _agentic_loop_chat(client, prompt, args, forbidden)


# OpenRouter thinking models (Kimi) must get their own reasoning back on the
# assistant tool-call turn, or the next request in the loop is rejected.
_REASONING_REPLAY_MODELS = ("kimi-k2-thinking",)


def _needs_reasoning_replay(args: argparse.Namespace) -> bool:
    """True only for OpenRouter thinking models that need their reasoning replayed across tool calls."""
    if getattr(args, "_provider", None) != "openrouter":
        return False
    model = (getattr(args, "model_name", "") or "").lower()
    return any(tag in model for tag in _REASONING_REPLAY_MODELS)


def _reasoning_details_raw(msg):
    """Return raw reasoning_details blocks as dicts for verbatim replay, or None."""
    extra = getattr(msg, "model_extra", None) or {}
    det = getattr(msg, "reasoning_details", None)
    if det is None and isinstance(extra, dict):
        det = extra.get("reasoning_details")
    if not det:
        return None
    out = []
    for d in det:
        if isinstance(d, dict):
            out.append(d)
        else:
            dump = getattr(d, "model_dump", None)
            if callable(dump):
                try:
                    out.append(dump(exclude_none=True))
                except TypeError:                  # pragma: no cover (older pydantic)
                    out.append(dump())
            else:
                out.append({"type": getattr(d, "type", "reasoning.text"),
                            "text": getattr(d, "text", "")})
    return out or None


def _agentic_loop_chat(client: OpenAI, prompt: str, args: argparse.Namespace,
                       forbidden: Optional[List[str]] = None) -> dict:
    """Tool loop over /v1/chat/completions (OpenRouter, non-reasoning OpenAI)."""
    sys_prompt = _agentic_system_prompt(args)
    messages: List[dict] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user",   "content": prompt},
    ]
    n_tool_calls = 0
    tool_log: List[dict] = []
    reasoning_parts: List[str] = []
    step = 0
    answer = ""
    last_msg = None
    usage = {"input": 0, "output": 0, "reasoning": 0, "total": 0}

    while step < args.agentic_max_steps:
        step += 1
        kwargs = build_api_kwargs(args, prompt)  # model, reasoning and temperature settings
        kwargs["messages"]    = messages
        kwargs["tools"]       = _agentic_tools(args)
        kwargs["tool_choice"] = "auto"
        resp = _create_with_retry(client, kwargs, args)
        _acc_chat_usage(usage, resp)
        last_msg = resp.choices[0].message

        _r = _extract_reasoning(last_msg)
        if _r:
            reasoning_parts.append(_r)

        if not getattr(last_msg, "tool_calls", None):
            answer = (last_msg.content or "").strip()
            break

        # record the assistant's tool-call turn, then run each call
        _asst = {
            "role": "assistant",
            "content": last_msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name,
                              "arguments": tc.function.arguments}}
                for tc in last_msg.tool_calls
            ],
        }
        # Kimi only: replay the model's reasoning (structured blocks, else plain text).
        # Other models get the plain dict.
        if _needs_reasoning_replay(args):
            _rd = _reasoning_details_raw(last_msg)
            if _rd:
                _asst["reasoning_details"] = _rd
            elif _r:
                _asst["reasoning_content"] = _r
        messages.append(_asst)
        for tc in last_msg.tool_calls:
            n_tool_calls += 1
            out = _run_tool_call(tc, args, forbidden)
            _log_tool_entry(tool_log, step, tc.function.name,
                            tc.function.arguments, out, args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": out,
            })

    # step budget used up mid-loop: ask for a final tool-free answer
    if not answer:
        try:
            kwargs = build_api_kwargs(args, prompt)
            kwargs["messages"] = messages + [
                {"role": "user", "content": _AGENTIC_FORCE_FINAL}
            ]
            resp   = _create_with_retry(client, kwargs, args)
            _acc_chat_usage(usage, resp)
            _fmsg = resp.choices[0].message
            _r = _extract_reasoning(_fmsg)
            if _r:
                reasoning_parts.append(_r)
            answer = (_fmsg.content or "").strip()
        except Exception as exc:
            answer = (last_msg.content or "").strip() if last_msg else ""
            print(f"\n  [agentic] final-answer call failed: {exc}")

    answer = _strip_code_fence(answer)
    hit_max = (step >= args.agentic_max_steps and last_msg is not None
               and bool(getattr(last_msg, "tool_calls", None)))
    return {"answer": answer, "reasoning": "\n\n".join(reasoning_parts),
            "n_tool_calls": n_tool_calls,
            "tools_used": sorted({e["tool"] for e in tool_log}),
            "tool_log": tool_log,
            "n_steps": step, "hit_max_steps": hit_max, "finish_reason": "",
            "input_tokens": usage["input"], "output_tokens": usage["output"],
            "reasoning_tokens": usage["reasoning"], "total_tokens": usage["total"]}


# Anthropic agentic path (Messages tool_use loop)
def _anthropic_tools(args: argparse.Namespace) -> List[dict]:
    """Return the agentic tools in Anthropic Messages format."""
    out = []
    for t in _agentic_tools(args):
        f = t["function"]
        out.append({"name": f["name"],
                    "description": f["description"],
                    "input_schema": f["parameters"]})
    return out


def _ant_block_to_dict(b) -> dict:
    """Serialise a response content block for replay; thinking blocks must keep their signature."""
    if isinstance(b, dict):
        return b
    dump = getattr(b, "model_dump", None)
    if callable(dump):
        try:
            return dump(exclude_none=True)
        except TypeError:                          # pragma: no cover (older pydantic)
            return dump()
    return {"type": getattr(b, "type", "text"), "text": getattr(b, "text", "")}


def _agentic_loop_anthropic(client, prompt: str, args: argparse.Namespace,
                            forbidden: Optional[List[str]] = None) -> dict:
    """Tool loop over the native Anthropic Messages API.
    Thinking blocks are replayed verbatim and their text goes to the `reasoning` column.
    """
    base = build_anthropic_kwargs(args, prompt)  # model, max_tokens, thinking
    base.pop("messages", None)
    base["system"] = _agentic_system_prompt(args)  # top-level parameter
    tools = _anthropic_tools(args)

    messages: List[dict] = [{"role": "user", "content": prompt}]
    n_tool_calls = 0
    tool_log: List[dict] = []
    reasoning_parts: List[str] = []
    step = 0
    answer = ""
    had_tool_use = False
    last_stop = ""
    usage = {"input": 0, "output": 0, "reasoning": 0, "total": 0}

    while step < args.agentic_max_steps:
        step += 1
        kw = dict(base)
        kw["messages"] = messages
        kw["tools"]    = tools
        resp = _anthropic_create_with_retry(client, kw, args)
        _acc_anthropic_usage(usage, resp)
        last_stop = getattr(resp, "stop_reason", "") or ""

        text, thinking, tool_uses = _anthropic_split_blocks(resp)
        if thinking:
            reasoning_parts.append(thinking)

        if not tool_uses:
            answer = text
            had_tool_use = False
            break

        had_tool_use = True
        # replay the assistant turn verbatim (thinking, text, tool_use blocks)
        messages.append({"role": "assistant",
                         "content": [_ant_block_to_dict(b) for b in (resp.content or [])]})

        results = []
        for tu in tool_uses:
            n_tool_calls += 1
            tname = tu.get("name") if isinstance(tu, dict) else getattr(tu, "name", "")
            tinput = tu.get("input") if isinstance(tu, dict) else getattr(tu, "input", {})
            tid = tu.get("id") if isinstance(tu, dict) else getattr(tu, "id", "")
            arg_json = json.dumps(tinput or {}, ensure_ascii=False)
            out = _dispatch_tool(tname, arg_json, args, forbidden)
            _log_tool_entry(tool_log, step, tname, arg_json, out, args)
            results.append({"type": "tool_result", "tool_use_id": tid, "content": out})
        messages.append({"role": "user", "content": results})

    # Step budget used up: ask for a final answer. Roles must alternate, so the request
    # goes inside the trailing tool_result user turn.
    if not answer:
        try:
            final_msgs = list(messages)
            if final_msgs and final_msgs[-1]["role"] == "user" \
                    and isinstance(final_msgs[-1]["content"], list):
                final_msgs[-1] = {
                    "role": "user",
                    "content": list(final_msgs[-1]["content"])
                               + [{"type": "text", "text": _AGENTIC_FORCE_FINAL}],
                }
            else:
                final_msgs.append({"role": "user", "content": _AGENTIC_FORCE_FINAL})
            kw = dict(base)
            kw["messages"] = final_msgs  # no tools, so the model must answer
            resp = _anthropic_create_with_retry(client, kw, args)
            _acc_anthropic_usage(usage, resp)
            last_stop = getattr(resp, "stop_reason", "") or last_stop
            text, thinking, _ = _anthropic_split_blocks(resp)
            if thinking:
                reasoning_parts.append(thinking)
            answer = text
        except Exception as exc:
            print(f"\n  [agentic] final-answer call failed: {exc}")

    answer = _strip_code_fence(answer)
    hit_max = step >= args.agentic_max_steps and had_tool_use
    return {"answer": answer, "reasoning": "\n\n".join(p for p in reasoning_parts if p),
            "n_tool_calls": n_tool_calls,
            "tools_used": sorted({e["tool"] for e in tool_log}),
            "tool_log": tool_log,
            "n_steps": step, "hit_max_steps": hit_max,
            "finish_reason": ("incomplete:max_tokens" if last_stop == "max_tokens" else ""),
            "input_tokens": usage["input"], "output_tokens": usage["output"],
            "reasoning_tokens": usage["reasoning"], "total_tokens": usage["total"]}


# Responses API helpers (native OpenAI agentic path)
def _tools_for_responses(args: argparse.Namespace) -> List[dict]:
    """Return tools in the flat Responses API schema."""
    out = []
    for t in _agentic_tools(args):
        f = t["function"]
        out.append({"type": "function", "name": f["name"],
                    "description": f["description"], "parameters": f["parameters"]})
    return out


def _responses_base_kwargs(args: argparse.Namespace) -> dict:
    kw: dict = {"model": args.model_name, "max_output_tokens": args.max_output_tokens}
    if is_reasoning_model(args.model_name):
        if args.reasoning_effort not in ("none", ""):
            kw["reasoning"] = {"effort": args.reasoning_effort}
    else:
        kw["temperature"] = args.temperature
        kw["top_p"]       = args.top_p
    return kw


def _responses_create_with_retry(client: OpenAI, kwargs: dict, args: argparse.Namespace):
    last_exc = None
    for attempt in range(args.retry_attempts):
        try:
            return client.responses.create(**kwargs)
        except RateLimitError as exc:
            last_exc = exc
            delay = args.retry_base_delay * (2 ** attempt)
            print(f"\n  [RateLimit] Sleeping {delay:.1f}s (attempt {attempt+1})...")
            time.sleep(delay)
        except BadRequestError:
            raise
        except Exception as exc:
            last_exc = exc
            delay = args.retry_base_delay * (2 ** attempt)
            print(f"\n  [APIError] {exc}  Sleeping {delay:.1f}s...")
            time.sleep(delay)
    raise RuntimeError(f"All {args.retry_attempts} retries failed. Last: {last_exc}")


def _responses_text(resp) -> str:
    """Return the final assistant text from a Responses object."""
    txt = getattr(resp, "output_text", None)
    if txt:
        return txt.strip()
    parts = []
    for o in (getattr(resp, "output", None) or []):
        if getattr(o, "type", None) == "message":
            for c in (getattr(o, "content", None) or []):
                t = getattr(c, "text", None)
                if t:
                    parts.append(t)
    return "".join(parts).strip()


def _agentic_loop_responses(client: OpenAI, prompt: str, args: argparse.Namespace,
                            forbidden: Optional[List[str]] = None) -> dict:
    """Tool loop over /v1/responses, chaining turns with previous_response_id."""
    tools = _tools_for_responses(args)
    base  = _responses_base_kwargs(args)
    next_input: List[dict] = [
        {"role": "system", "content": _agentic_system_prompt(args)},
        {"role": "user",   "content": prompt},
    ]
    prev_id = None
    n_tool_calls = 0
    tool_log: List[dict] = []
    step = 0
    answer = ""
    had_fc = False
    last_resp = None
    usage = {"input": 0, "output": 0, "reasoning": 0, "total": 0}

    while step < args.agentic_max_steps:
        step += 1
        kw = dict(base)
        kw["tools"]       = tools
        kw["tool_choice"] = "auto"
        kw["input"]       = next_input
        if prev_id is not None:
            kw["previous_response_id"] = prev_id
        resp = _responses_create_with_retry(client, kw, args)
        last_resp = resp
        prev_id = resp.id
        _acc_responses_usage(usage, resp)

        fcs = [o for o in (resp.output or []) if getattr(o, "type", None) == "function_call"]
        if not fcs:
            answer = _responses_text(resp)
            had_fc = False
            break

        had_fc = True
        next_input = []
        for fc in fcs:
            n_tool_calls += 1
            out = _dispatch_tool(fc.name, fc.arguments, args, forbidden)
            _log_tool_entry(tool_log, step, fc.name, fc.arguments, out, args)
            next_input.append({
                "type":    "function_call_output",
                "call_id": fc.call_id,
                "output":  out,
            })

    # out of steps mid-loop: ask for a final tool-free answer
    if not answer:
        try:
            kw = dict(base)
            kw["input"] = next_input + [
                {"role": "user", "content": _AGENTIC_FORCE_FINAL}
            ]
            if prev_id is not None:
                kw["previous_response_id"] = prev_id
            resp      = _responses_create_with_retry(client, kw, args)
            last_resp = resp
            answer    = _responses_text(resp)
            _acc_responses_usage(usage, resp)
        except Exception as exc:
            print(f"\n  [agentic] final-answer call failed: {exc}")

    answer = _strip_code_fence(answer)
    hit_max = step >= args.agentic_max_steps and had_fc
    return {"answer": answer, "reasoning": "",
            "n_tool_calls": n_tool_calls,
            "tools_used": sorted({e["tool"] for e in tool_log}),
            "tool_log": tool_log,
            "n_steps": step, "hit_max_steps": hit_max,
            "finish_reason": _responses_finish_reason(last_resp),
            "input_tokens": usage["input"], "output_tokens": usage["output"],
            "reasoning_tokens": usage["reasoning"], "total_tokens": usage["total"]}


def _agentic_loop_hosted(client: OpenAI, prompt: str, args: argparse.Namespace,
                         forbidden: Optional[List[str]] = None) -> dict:
    """Agentic run with OpenAI's hosted code_interpreter (one request, no client loop).
    The library ban is prompt-only here; executed cells are logged to tool_log.
    """
    kw = _responses_base_kwargs(args)
    kw["tools"] = [{"type": "code_interpreter", "container": {"type": "auto"}}]
    # code outputs are only returned when requested
    kw["include"] = ["code_interpreter_call.outputs"]
    kw["input"] = [
        {"role": "system", "content": _AGENTIC_SYSTEM_PROMPT_SOFT},
        {"role": "user",   "content": prompt},
    ]
    usage = {"input": 0, "output": 0, "reasoning": 0, "total": 0}
    resp = _responses_create_with_retry(client, kw, args)
    _acc_responses_usage(usage, resp)

    tool_log: List[dict] = []
    for o in (getattr(resp, "output", None) or []):
        if getattr(o, "type", None) == "code_interpreter_call":
            outs = []
            for r in (getattr(o, "outputs", None) or []):
                logs = getattr(r, "logs", None)
                outs.append(logs if logs is not None
                            else f"[{getattr(r, 'type', 'output')}]")
            _code = getattr(o, "code", "") or ""
            tool_log.append({
                "step":      len(tool_log) + 1,
                "tool":      "code_interpreter",
                "arguments": _code[:args.tool_log_arg_cap],
                "output":    "\n".join(outs)[:args.tool_log_out_cap],
                "imports":   sorted(_imports_in_code(_code)),
            })

    answer = _strip_code_fence(_responses_text(resp))
    return {"answer": answer, "reasoning": "",
            "n_tool_calls": len(tool_log),
            "tools_used": (["code_interpreter"] if tool_log else []),
            "tool_log": tool_log,
            "n_steps": 1, "hit_max_steps": False,
            "finish_reason": _responses_finish_reason(resp),
            "input_tokens": usage["input"], "output_tokens": usage["output"],
            "reasoning_tokens": usage["reasoning"], "total_tokens": usage["total"]}


def _acc_responses_usage(acc: dict, resp) -> None:
    """Add one Responses object's token usage to the running total."""
    u = getattr(resp, "usage", None)
    if u is None:
        return
    acc["input"]  += int(getattr(u, "input_tokens", 0) or 0)
    acc["output"] += int(getattr(u, "output_tokens", 0) or 0)
    acc["total"]  += int(getattr(u, "total_tokens", 0) or 0)
    det = getattr(u, "output_tokens_details", None)
    if det is not None:
        acc["reasoning"] += int(getattr(det, "reasoning_tokens", 0) or 0)


def _acc_chat_usage(acc: dict, resp) -> None:
    """Add one chat.completions object's token usage to the running total."""
    u = getattr(resp, "usage", None)
    if u is None:
        return
    acc["input"]  += int(getattr(u, "prompt_tokens", 0) or 0)
    acc["output"] += int(getattr(u, "completion_tokens", 0) or 0)
    acc["total"]  += int(getattr(u, "total_tokens", 0) or 0)
    det = getattr(u, "completion_tokens_details", None)
    if det is not None:
        acc["reasoning"] += int(getattr(det, "reasoning_tokens", 0) or 0)


def _acc_anthropic_usage(acc: dict, message) -> None:
    """Add one Anthropic Message's token usage to the running total (reasoning stays 0)."""
    u = _anthropic_usage(message)
    acc["input"]     += u["input_tokens"]
    acc["output"]    += u["output_tokens"]
    acc["reasoning"] += u["reasoning_tokens"]
    acc["total"]     += u["total_tokens"]


def _responses_finish_reason(resp) -> str:
    """Return '' normally, or 'incomplete:<reason>' when the model was cut off."""
    if resp is None:
        return ""
    if getattr(resp, "status", None) == "incomplete":
        det = getattr(resp, "incomplete_details", None)
        reason = getattr(det, "reason", None) or (det.get("reason") if isinstance(det, dict) else None)
        return f"incomplete:{reason or 'unknown'}"
    return ""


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


# Standard (real-time) inference
# openpyxl rejects control chars other than \t \n \r (e.g. a stray \x0c from "\f" in
# the JSONL), so they are stripped from string cells before writing.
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


def get_pending(df: pd.DataFrame, errors_only: bool = False) -> List[int]:
    """Return rows that still need an API call.
    With errors_only, only 'error' rows are retried; 'empty' rows (budget spent on reasoning) are kept.
    """
    st = df["generation_status"].astype(str).str.strip()
    if errors_only:
        return df[st == "error"].index.tolist()
    empty = df["model_answer"].isna() | (df["model_answer"].astype(str).str.strip() == "")
    bad   = df["generation_status"].isna() | (st != "success")
    return df[empty | bad].index.tolist()


def run_standard(
    df: pd.DataFrame,
    prob_col: str,
    eval_version: str,
    output_file: Path,
    args: argparse.Namespace,
    client: Any,
) -> None:
    errors_only = bool(getattr(args, "retry_errors_only", False))
    pending = get_pending(df, errors_only=errors_only)
    print(f"\n[{eval_version}] Pending: {len(pending)} / {len(df)}"
          f"{'  (errors only - empty rows preserved)' if errors_only else ''}")
    if not pending:
        print(f"  [{eval_version}] Already complete.")
        return

    # reasoning columns exist on all paths, not just agentic
    for _c in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
        if _c not in df.columns:
            df[_c] = 0
    if "reasoning" not in df.columns:
        df["reasoning"] = ""
    else:
        df["reasoning"] = df["reasoning"].fillna("").astype(str)

    agentic = getattr(args, "_agentic", False)
    if agentic:
        for _c in ("n_tool_calls", "n_steps", "hit_max_steps",
                   "input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
            if _c not in df.columns:
                df[_c] = 0
        for _c in ("finish_reason", "tools_used", "tool_log",
                   "libraries_used", "violated_libs"):
            if _c not in df.columns:
                df[_c] = ""
            else:
                df[_c] = df[_c].fillna("").astype(str)
        if getattr(args, "hosted_tools", False):
            print(f"  [{eval_version}] agentic mode ON - HOSTED code_interpreter "
                  f"(OpenAI sandbox, prompt-only library ban)")
        elif _is_soft(args) and CONSTRAINT_DATASETS.get(args.dataset_name, {}).get("no_ban"):
            print(f"  [{eval_version}] agentic mode ON - tools={list(TOOL_IMPLS)} "
                  f"max_steps={args.agentic_max_steps} ban=NONE (free tool)")
        else:
            print(f"  [{eval_version}] agentic mode ON - tools={list(TOOL_IMPLS)} "
                  f"max_steps={args.agentic_max_steps} "
                  f"ban={'prompt-only' if args.soft_ban else 'enforced'}")

    if getattr(args, "dry_run", False):
        _idx0   = pending[0]
        _prompt = build_prompt(str(df.at[_idx0, prob_col] or ""), args.dataset_name)
        _dry_run_report([{"custom_id": _custom_id(eval_version, _idx0, args),
                          "params" if _is_anthropic(args) else "body":
                              build_api_kwargs(args, _prompt)}],
                        {eval_version: output_file}, args, n_calls=len(pending))
        return

    t_start = time.time()
    for n, idx in enumerate(tqdm(pending, desc=eval_version), 1):
        problem = str(df.at[idx, prob_col] or "")
        prompt  = build_prompt(problem, args.dataset_name)
        kwargs  = build_api_kwargs(args, prompt)
        t0      = time.time()
        try:
            finish_reason = ""
            if agentic:
                forbidden = _row_forbidden(df, idx, args)
                if _augment_enabled(args):
                    _soft = _is_soft(args)
                    prompt = _augment_agentic_prompt(prompt, forbidden, soft=_soft)  # goes into prompt_used
                _res   = run_agentic_row(client, prompt, args, eval_version, forbidden=forbidden)
                answer = _res["answer"]
                finish_reason = _res.get("finish_reason", "")
                df.at[idx, "n_tool_calls"]  = _res["n_tool_calls"]
                df.at[idx, "n_steps"]       = _res["n_steps"]
                df.at[idx, "hit_max_steps"] = int(_res["hit_max_steps"])
                df.at[idx, "finish_reason"] = finish_reason
                df.at[idx, "reasoning"]        = (_res.get("reasoning") or "")[:_XLSX_CELL_CAP]
                df.at[idx, "input_tokens"]     = _res.get("input_tokens", 0)
                df.at[idx, "output_tokens"]    = _res.get("output_tokens", 0)
                df.at[idx, "reasoning_tokens"] = _res.get("reasoning_tokens", 0)
                df.at[idx, "total_tokens"]     = _res.get("total_tokens", 0)
                # per-row tool telemetry: which tools ran and the truncated transcript
                df.at[idx, "tools_used"] = ", ".join(_res.get("tools_used", []))
                df.at[idx, "tool_log"]   = json.dumps(
                    _res.get("tool_log", []), ensure_ascii=False)[:_XLSX_CELL_CAP]
                # libraries the code imported, and which were on the row's forbidden list
                _libs = _libraries_from_tool_log(_res.get("tool_log", []))
                df.at[idx, "libraries_used"] = ", ".join(sorted(_libs))
                df.at[idx, "violated_libs"]  = ", ".join(sorted(_libs & set(forbidden)))
            else:
                _res   = call_with_retry(client, kwargs, args)
                answer = _res["answer"]
                df.at[idx, "reasoning"]        = (_res.get("reasoning") or "")[:_XLSX_CELL_CAP]
                df.at[idx, "input_tokens"]     = _res.get("input_tokens", 0)
                df.at[idx, "output_tokens"]    = _res.get("output_tokens", 0)
                df.at[idx, "reasoning_tokens"] = _res.get("reasoning_tokens", 0)
                df.at[idx, "total_tokens"]     = _res.get("total_tokens", 0)
            # An empty answer is not a success, so --resume retries it; finish_reason shows
            # truncation when the budget went to reasoning.
            has_answer = bool(str(answer).strip())
            df.at[idx, "prompt_used"]        = prompt
            df.at[idx, "model_answer"]        = answer
            df.at[idx, "model_name"]          = args.model_name
            df.at[idx, "dataset_name"]        = args.dataset_name
            df.at[idx, "eval_version"]        = eval_version
            df.at[idx, "generation_status"]   = "success" if has_answer else "empty"
            df.at[idx, "error_message"]       = "" if has_answer else (finish_reason or "empty model_answer")
            df.at[idx, "generation_seconds"]  = time.time() - t0
        except Exception as exc:
            df.at[idx, "prompt_used"]        = prompt
            df.at[idx, "model_name"]         = args.model_name
            df.at[idx, "dataset_name"]       = args.dataset_name
            df.at[idx, "eval_version"]       = eval_version
            df.at[idx, "generation_status"]  = "error"
            df.at[idx, "error_message"]      = str(exc)
            df.at[idx, "generation_seconds"] = time.time() - t0
            print(f"\n  [ERROR] idx={idx}: {exc}")

        if n % args.save_every == 0:
            _save_xlsx(df, output_file)
            print(f"\n  [{eval_version}] Saved ({n}/{len(pending)})")

    _save_xlsx(df, output_file)
    elapsed = time.time() - t_start
    print(f"  [{eval_version}] Done in {elapsed:.1f}s -> {output_file}")
    _save_metadata(df, eval_version, output_file, args, elapsed)


def _save_metadata(
    df: pd.DataFrame,
    eval_version: str,
    output_file: Path,
    args: argparse.Namespace,
    elapsed: float,
) -> None:
    reasoning = is_reasoning_model(args.model_name)
    _think_mode   = _anthropic_thinking_mode(args)  # off / adaptive / budget
    _think_budget = _anthropic_thinking_budget(args)  # 0 unless the fixed-budget path
    # OpenAI reasoning models and Claude with thinking both drop temperature/top_p
    _reasoning_like = bool(reasoning or _think_mode != "off")
    # constraint datasets have no per-condition "input_file", so use .get()
    input_file = (
        DATASET_CONFIGS.get(args.dataset_name, {})
        .get(eval_version, {})
        .get("input_file", "N/A")
    )
    # no_ban datasets: no ban in the tool or the prompt, so report "none"
    _no_ban = bool(CONSTRAINT_DATASETS.get(args.dataset_name, {}).get("no_ban", False))
    meta: Dict[str, Any] = {
        "model_name":        args.model_name,
        "model_type":        "closed-source",
        "provider":          getattr(args, "_provider", "unknown"),
        "dataset_name":      args.dataset_name,
        "eval_version":      eval_version,
        "input_file":        str(input_file),
        "output_file":       str(output_file),
        "sample_ids_file":   str(args.sample_ids_file) if args.sample_ids_file else None,
        "sample_n":          getattr(args, "_n_used", None),
        "sample_seed":       getattr(args, "_seed_used", None),
        "max_output_tokens": args.max_output_tokens,
        # Record what was sent; on Anthropic only one sampler goes out.
        "temperature":       ("N/A (reasoning model)" if _reasoning_like
                              else args.temperature
                              if (not _is_anthropic(args)
                                  or _anthropic_sampler(args) == "temperature")
                              else "not sent (Anthropic accepts only one sampler)"),
        "top_p":             ("N/A (reasoning model)" if _reasoning_like
                              else args.top_p
                              if (not _is_anthropic(args)
                                  or _anthropic_sampler(args) == "top_p")
                              else "not sent (Anthropic accepts only one sampler)"),
        "reasoning_effort":  args.reasoning_effort if _reasoning_like else "N/A",
        # Anthropic extended thinking (0 / "N/A" when off or on another provider)
        "anthropic_thinking":      _think_mode != "off",
        "anthropic_thinking_mode": _think_mode,
        "anthropic_effort":        (_anthropic_effort(args)
                                    if _think_mode == "adaptive" else "N/A"),
        "thinking_budget_tokens":  (_think_budget if _think_mode == "budget"
                                    else "N/A (adaptive: Claude allocates within max_tokens)"
                                    if _think_mode == "adaptive" else "N/A"),
        "system_prompt":     getattr(args, "system_prompt", None),
        "system_role":       ("N/A (anthropic uses the `system` parameter)"
                              if _is_anthropic(args) else getattr(args, "system_role", "system")),
        "reasoning_max_tokens": (getattr(args, "reasoning_max_tokens", 0) or "N/A"),
        "retry_errors_only": bool(getattr(args, "retry_errors_only", False)),
        "eval_noop":         args.eval_noop,
        "all_variants":      args.all_variants,
        "agentic":           getattr(args, "_agentic", False),
        "agentic_max_steps": ("N/A (hosted: model iterates internally)"
                              if getattr(args, "hosted_tools", False)
                              else args.agentic_max_steps if getattr(args, "_agentic", False)
                              else "N/A"),
        "agentic_tools":     (["code_interpreter (OpenAI hosted)"]
                              if getattr(args, "hosted_tools", False)
                              else list(TOOL_IMPLS) if getattr(args, "_agentic", False)
                              else "N/A"),
        "tool_mode":         ("hosted_code_interpreter" if getattr(args, "hosted_tools", False)
                              else "custom_python" if getattr(args, "_agentic", False)
                              else "N/A"),
        "library_ban":       ("none" if (_no_ban and getattr(args, "_agentic", False))
                              else "prompt_only" if (getattr(args, "hosted_tools", False)
                                                     or getattr(args, "soft_ban", False))
                              else "enforced" if getattr(args, "_agentic", False)
                              else "N/A"),
        "num_rows":          int(len(df)),
        "elapsed_seconds":   elapsed,
        "dataset_generation": "v2",
    }
    # aggregate reasoning-token counts; always 0 on Anthropic (see rows_with_reasoning_text)
    if "reasoning_tokens" in df.columns:
        meta["total_reasoning_tokens"] = int(pd.to_numeric(
            df["reasoning_tokens"], errors="coerce").fillna(0).sum())
        if _is_anthropic(args):
            meta["reasoning_tokens_note"] = (
                "Anthropic bills thinking tokens as output_tokens and does not report "
                "them separately, so reasoning_tokens is 0 by design.")
    if "reasoning" in df.columns:
        meta["rows_with_reasoning_text"] = int(
            (df["reasoning"].fillna("").astype(str).str.strip() != "").sum())
    if getattr(args, "_agentic", False):
        # aggregate tool-usage summary for the sheet
        if "n_tool_calls" in df.columns:
            meta["total_tool_calls"] = int(pd.to_numeric(
                df["n_tool_calls"], errors="coerce").fillna(0).sum())
        if "tools_used" in df.columns:
            used: set = set()
            for v in df["tools_used"].fillna("").astype(str):
                used.update(t.strip() for t in v.split(",") if t.strip())
            meta["tools_actually_used"] = sorted(used)
    meta_path = output_file.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  [{eval_version}] Metadata: {meta_path}")


# Batch API
def _estimate_cost(args: argparse.Namespace, n_calls: int) -> float:
    prices = _get_pricing(args.model_name)
    if not prices:
        return 0.0
    if getattr(args, "_agentic", False):
        # agentic: the conversation is resent per step and reasoning counts as output.
        # Rough per-row averages at low effort: ~1000 in / ~900 out.
        avg_in, avg_out = 1000, min(900, args.max_output_tokens)
    else:
        avg_in, avg_out = 400, args.max_output_tokens
    return (n_calls * avg_in / 1_000_000 * prices["input"]
            + n_calls * avg_out / 1_000_000 * prices["output"])


def _dry_run_report(requests_payload: List[dict], output_files: Dict[str, Path],
                    args: argparse.Namespace, n_calls: Optional[int] = None) -> None:
    """--dry-run: show what would be sent and stop without calling or writing anything."""
    n = n_calls if n_calls is not None else len(requests_payload)
    print("\n" + "=" * 72)
    print("DRY RUN - nothing was sent and no files were written")
    print("=" * 72)
    print(f"  requests that WOULD be submitted : {n}")
    prices = _get_pricing(args.model_name)
    if prices:
        std = _estimate_cost(args, n)
        print(f"  est. cost (standard)             : ${std:.2f}")
        print(f"  est. cost (batch, 50% off)       : ${std * 0.5:.2f}")
        print(f"  (assumes ~{args.max_output_tokens} output tokens/row - the ceiling. "
              f"Real spend is lower when rows finish early.)")
    else:
        print(f"  est. cost                        : unknown "
              f"(no PRICING entry for '{args.model_name}')")
    print("  would write:")
    for v, p in output_files.items():
        print(f"    {v:16s} -> {p}")
    if requests_payload:
        body = requests_payload[0].get("params") or requests_payload[0].get("body") or {}
        shown = {k: v for k, v in body.items() if k != "messages"}
        print("\n  EXACT request payload for the first row (messages elided):")
        for line in json.dumps(shown, indent=2).splitlines():
            print("    " + line)
        msgs = body.get("messages") or []
        if msgs:
            txt = str(msgs[0].get("content", ""))
            print(f"\n  first prompt ({len(txt)} chars), truncated:")
            for line in txt[:400].splitlines():
                print("    | " + line)
    print("\n  Re-run without --dry-run to actually submit.")
    print("=" * 72)


def print_cost_estimate(args: argparse.Namespace, version_rows: Dict[str, int]) -> None:
    prices = _get_pricing(args.model_name)
    if not prices:
        return
    total = sum(version_rows.values())
    std   = _estimate_cost(args, total)
    print(f"\nCost estimate for {total} total calls ({', '.join(f'{v}={n}' for v,n in version_rows.items())}):")
    print(f"  Standard API : ${std:.4f}")
    print(f"  Batch API    : ${std * 0.5:.4f}  (50% off, use --use-batch-api)")


# Provider-agnostic batch code.
# Anthropic requires custom_id to match ^[a-zA-Z0-9_-]{1,64}$; OpenAI is less strict.
_CID_SAFE_RE = re.compile(r"[^a-zA-Z0-9_-]")


def _custom_id(eval_version: str, idx: Any, args: argparse.Namespace) -> str:
    """Return a stable per-row batch key, sanitised and hash-shortened for Anthropic."""
    cid = f"{eval_version}__idx{idx}"
    if not _is_anthropic(args):
        return cid
    safe = _CID_SAFE_RE.sub("-", cid)
    if len(safe) > 64:
        h = hashlib.sha1(cid.encode("utf-8")).hexdigest()[:8]
        safe = safe[:55] + "-" + h
    return safe


def _batch_retrieve(client: Any, args: argparse.Namespace, batch_id: str):
    """Fetch a batch object from whichever provider created it."""
    if _is_anthropic(args):
        return client.messages.batches.retrieve(batch_id)
    return client.batches.retrieve(batch_id)


def _batch_status(batch) -> str:
    """Map the provider's batch status to OpenAI's names ('completed' when done)."""
    st = getattr(batch, "status", None)
    if st:
        return str(st)
    ps = getattr(batch, "processing_status", None)
    if ps == "ended":
        return "completed"
    return str(ps or "unknown")


def _batch_progress_line(batch) -> str:
    """Return a one-line progress summary for either provider."""
    c = getattr(batch, "request_counts", None)
    if c is None:
        return f"  {_batch_status(batch)}"
    if hasattr(c, "succeeded"):        # Anthropic
        proc = getattr(c, "processing", 0)
        ok   = getattr(c, "succeeded", 0)
        err  = getattr(c, "errored", 0)
        canc = getattr(c, "canceled", 0)
        exp  = getattr(c, "expired", 0)
        tot  = proc + ok + err + canc + exp
        return (f"  {_batch_status(batch)}  succeeded={ok}  errored={err}  "
                f"processing={proc}  canceled={canc}  expired={exp}  total={tot}")
    return (f"  {_batch_status(batch)}  completed={getattr(c, 'completed', 0)}  "
            f"failed={getattr(c, 'failed', 0)}  total={getattr(c, 'total', 0)}")


def submit_batch(
    loaded: Dict[str, Tuple[pd.DataFrame, str]],
    output_files: Dict[str, Path],
    args: argparse.Namespace,
    client: Any,
) -> None:
    anth = _is_anthropic(args)
    print(f"\nPreparing Batch API submission... "
          f"({'Anthropic Message Batches' if anth else 'OpenAI /v1/chat/completions'})")
    requests_payload = []

    # --resume: submit only rows that still need an answer; the collectors leave the
    # other rows untouched.
    resuming = bool(getattr(args, "resume", False))
    submitted_ids: set = set()

    for eval_version, (df, pcol) in loaded.items():
        pending = set(get_pending(df)) if resuming else None
        if resuming:
            skipped = len(df) - len(pending)
            if skipped:
                print(f"  [{eval_version}] --resume: skipping {skipped} completed row(s), "
                      f"submitting {len(pending)}")
        for idx, row in df.iterrows():
            if pending is not None and idx not in pending:
                continue
            problem = str(row.get(pcol) or "")
            prompt  = build_prompt(problem, args.dataset_name)
            body    = build_api_kwargs(args, prompt)
            cid     = _custom_id(eval_version, idx, args)
            submitted_ids.add(cid)
            if anth:
                # Anthropic's Message Batches request shape: {custom_id, params}
                requests_payload.append({"custom_id": cid, "params": body})
            else:
                requests_payload.append({
                    "custom_id": cid,
                    "method":    "POST",
                    "url":       "/v1/chat/completions",
                    "body":      body,
                })

    total_calls = len(requests_payload)
    if getattr(args, "dry_run", False):
        _dry_run_report(requests_payload, output_files, args)
        return
    if total_calls == 0:
        print("  Nothing to submit - every row already has an answer. "
              "(Drop --resume to force a full re-run.)")
        return
    print(f"  Total requests      : {total_calls}")
    print(f"  Est. cost (standard): ${_estimate_cost(args, total_calls):.4f}")
    print(f"  Est. cost (batch)   : ${_estimate_cost(args, total_calls) * 0.5:.4f}")

    if anth:
        # No file upload; requests go inline with the create call.
        print("  Submitting message batch to Anthropic...", flush=True)
        batch = client.messages.batches.create(requests=requests_payload)
        batch_file_id = None
    else:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False,
                                         encoding="utf-8") as f:
            for req in requests_payload:
                f.write(json.dumps(req) + "\n")
            tmp = f.name

        print("  Uploading batch file to OpenAI...", flush=True)
        with open(tmp, "rb") as f:
            batch_file = client.files.create(file=f, purpose="batch")
        batch_file_id = batch_file.id

        batch = client.batches.create(
            input_file_id=batch_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )

    info = {
        "batch_id":          batch.id,
        "file_id":           batch_file_id,
        "dataset":           args.dataset_name,
        "model":             args.model_name,
        "provider":          getattr(args, "_provider", "unknown"),
        "eval_noop":         args.eval_noop,
        "all_variants":      args.all_variants,
        "versions":          list(loaded.keys()),
        "output_files":      {v: str(p) for v, p in output_files.items()},
        "sample_ids_file":   str(args.sample_ids_file) if args.sample_ids_file else None,
        "sample_n":          getattr(args, "_n_used", None),
        "sample_seed":       getattr(args, "_seed_used", None),
        "temperature":       args.temperature,
        "top_p":             args.top_p,
        "max_output_tokens": args.max_output_tokens,
        "reasoning_effort":  (args.reasoning_effort
                              if (is_reasoning_model(args.model_name)
                                  or _anthropic_thinking_on(args)) else "N/A"),
        # lets --collect-batch restore the thinking setup for the metadata
        "anthropic_thinking":      _anthropic_thinking_on(args),
        "anthropic_thinking_mode": _anthropic_thinking_mode(args),
        "anthropic_effort":        (_anthropic_effort(args)
                                    if _anthropic_thinking_mode(args) == "adaptive"
                                    else "N/A"),
        "thinking_budget_tokens":  _anthropic_thinking_budget(args) or "N/A",
        "omega_variants_dir":      (args.omega_variants_dir
                                    if args.dataset_name == "omega" else None),
    }
    info_path = (args.output_dir
                    / f"batch_info_{args.dataset_name}_{_safe_model(args)}.json")
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"\n[OK] Batch submitted!")
    print(f"     Batch ID  : {batch.id}")
    print(f"     Info file : {info_path}")
    print(f"\nTo collect results:")
    print(f"  python closed_source_inference.py --collect-batch \\")
    print(f"      --batch-info-file {info_path} \\")
    print(f"      --dataset-name {args.dataset_name} \\")
    if args.dataset_name in CONSTRAINT_DATASETS:
        print(f"      --constraint-dir {args.constraint_dir} \\")
    if args.sample_ids_file:
        print(f"      --sample-ids-file {args.sample_ids_file} \\")
    if args.eval_noop:
        print(f"      --eval-noop \\")
    if args.all_variants:
        print(f"      --all-variants \\")
    print(f"      --output-dir {args.output_dir}")

    print("\nPolling for completion (Ctrl+C to stop and collect later)...", flush=True)
    try:
        while True:
            time.sleep(30)
            batch = _batch_retrieve(client, args, batch.id)
            print(_batch_progress_line(batch))
            if _batch_status(batch) in ("completed", "failed", "expired", "cancelled",
                                        "canceled"):
                break
    except KeyboardInterrupt:
        print("\nInterrupted. Run --collect-batch later.")
        return

    if _batch_status(batch) == "completed":
        _collect_batch_results(client, batch, info, loaded, output_files, args)
    else:
        print(f"[WARN] Batch ended with status: {_batch_status(batch)}. Check dashboard.")


def collect_batch_cmd(args: argparse.Namespace, client: Any) -> None:
    if not args.batch_info_file or not args.batch_info_file.exists():
        print("[ERROR] --batch-info-file required for --collect-batch")
        sys.exit(1)

    info  = json.loads(args.batch_info_file.read_text(encoding="utf-8"))
    batch = _batch_retrieve(client, args, info["batch_id"])
    print(f"Batch {info['batch_id']} status: {_batch_status(batch)}")

    if _batch_status(batch) != "completed":
        print(f"  Not yet complete.{_batch_progress_line(batch)}")
        return

    dataset_cfg = DATASET_CONFIGS[args.dataset_name]
    id_col      = args.id_column or dataset_cfg.get("id_column", "ID")
    chosen_ids  = load_or_generate_ids(args, dataset_cfg)
    seed        = getattr(args, "_seed_used", args.sample_seed)

    versions    = info.get("versions", list(_BASE_VERSIONS))
    out_files   = {v: Path(p) for v, p in info["output_files"].items()}
    all_variants = info.get("all_variants", getattr(args, "all_variants", False))

    # Determine if noop was part of this batch
    noop_enabled = info.get("eval_noop", False)
    orig_ids_set = set(pd.read_excel(dataset_cfg["original"]["input_file"])
                       [id_col].astype(str).unique())
    noop_sym_map = (
        _build_noop_sym_id_map(args.dataset_name, id_col, orig_ids_set)
        if noop_enabled else None
    )

    loaded: Dict[str, Tuple[pd.DataFrame, str]] = {}
    for v in versions:
        sym_map = noop_sym_map if v == "noop_symbolic" else (
            _get_sym_id_map(args, dataset_cfg, id_col, orig_ids_set) if v == "symbolic" else None
        )
        df, pcol = load_version(args.dataset_name, v, id_col, chosen_ids, seed,
                                 out_files[v], False, sym_map, all_variants)
        loaded[v] = (df, pcol)

    _collect_batch_results(client, batch, info, loaded, out_files, args)


def _get_sym_id_map(args, dataset_cfg, id_col, orig_ids):
    sym_df     = pd.read_excel(dataset_cfg["symbolic"]["input_file"])
    raw_sym    = sym_df[id_col].astype(str)
    sample_sym = raw_sym.iloc[0]
    if sample_sym in orig_ids:
        return None
    for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
        if sep in sample_sym and sample_sym.split(sep)[0] in orig_ids:
            m: dict = {}
            for r in raw_sym:
                m.setdefault(r.split(sep)[0], []).append(r)
            return m
    return None


def _row_already_done(row) -> bool:
    """True when a row already has a successful answer, so collectors do not overwrite it."""
    return (str(row.get("generation_status", "") or "").strip() == "success"
            and str(row.get("model_answer", "") or "").strip() != "")


def _prep_result_columns(loaded: Dict[str, Tuple[pd.DataFrame, str]]) -> None:
    """Add reasoning and token columns to every loaded frame."""
    for _v, (df, _p) in loaded.items():
        for _c in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
            if _c not in df.columns:
                df[_c] = 0
        if "reasoning" not in df.columns:
            df["reasoning"] = ""


def _collect_batch_results(
    client: Any,
    batch,
    info: dict,
    loaded: Dict[str, Tuple[pd.DataFrame, str]],
    output_files: Dict[str, Path],
    args: argparse.Namespace,
) -> None:
    if _is_anthropic(args):
        _collect_batch_results_anthropic(client, batch, info, loaded, output_files, args)
        return

    print("  Downloading results...", flush=True)
    content = client.files.content(batch.output_file_id)
    results: dict = {}
    for line in content.text.splitlines():
        r = json.loads(line)
        results[r["custom_id"]] = r

    _prep_result_columns(loaded)

    for eval_version, (df, pcol) in loaded.items():
        out_file = output_files[eval_version]
        for idx, row in df.iterrows():
            cid     = _custom_id(eval_version, idx, args)
            result  = results.get(cid)
            problem = str(row.get(pcol) or "")
            prompt  = build_prompt(problem, args.dataset_name)

            df.at[idx, "prompt_used"]  = prompt
            df.at[idx, "model_name"]   = info["model"]
            df.at[idx, "dataset_name"] = args.dataset_name
            df.at[idx, "eval_version"] = eval_version

            # A row skipped by --resume (already answered) must not be overwritten with an error.
            if result is None and _row_already_done(row):
                continue

            if result is None or result.get("error"):
                df.at[idx, "generation_status"] = "error"
                df.at[idx, "error_message"]      = str(result.get("error") if result else "missing")
                df.at[idx, "model_answer"]       = ""
            else:
                body  = result["response"]["body"]
                bmsg  = body["choices"][0]["message"]
                text  = _strip_code_fence(bmsg.get("content"))
                usage = body.get("usage", {}) or {}
                det   = usage.get("completion_tokens_details", {}) or {}
                df.at[idx, "generation_status"] = "success" if text else "empty"
                df.at[idx, "model_answer"]       = text
                df.at[idx, "error_message"]      = "" if text else "empty model_answer"
                # reasoning text (OpenRouter open models) and token counts (all models)
                df.at[idx, "reasoning"]        = str(bmsg.get("reasoning")
                                                     or bmsg.get("reasoning_content") or "")[:_XLSX_CELL_CAP]
                df.at[idx, "input_tokens"]     = usage.get("prompt_tokens", 0)
                df.at[idx, "output_tokens"]    = usage.get("completion_tokens", 0)
                df.at[idx, "reasoning_tokens"] = det.get("reasoning_tokens", 0)
                df.at[idx, "total_tokens"]     = usage.get("total_tokens", 0)

        _save_xlsx(df, out_file)
        n_ok  = (df["generation_status"] == "success").sum()
        n_err = (df["generation_status"] == "error").sum()
        print(f"  [{eval_version}] {n_ok} success, {n_err} errors -> {out_file}")
        # Write the same .metadata.json as the real-time path; elapsed is 0.0 for batches.
        _save_metadata(df, eval_version, out_file, args, elapsed=0.0)


def _collect_batch_results_anthropic(
    client: Any,
    batch,
    info: dict,
    loaded: Dict[str, Tuple[pd.DataFrame, str]],
    output_files: Dict[str, Path],
    args: argparse.Namespace,
) -> None:
    """Collect Anthropic Message Batches results into the same sheets as the OpenAI path."""
    print("  Streaming results from Anthropic...", flush=True)
    results: Dict[str, Any] = {}
    n_seen = 0
    for entry in client.messages.batches.results(batch.id):
        cid = (entry.get("custom_id") if isinstance(entry, dict)
               else getattr(entry, "custom_id", None))
        if cid:
            results[str(cid)] = entry
            n_seen += 1
    print(f"  Received {n_seen} result entries.")

    _prep_result_columns(loaded)

    for eval_version, (df, pcol) in loaded.items():
        out_file = output_files[eval_version]
        for idx, row in df.iterrows():
            cid     = _custom_id(eval_version, idx, args)
            entry   = results.get(cid)
            problem = str(row.get(pcol) or "")
            prompt  = build_prompt(problem, args.dataset_name)

            df.at[idx, "prompt_used"]  = prompt
            df.at[idx, "model_name"]   = info["model"]
            df.at[idx, "dataset_name"] = args.dataset_name
            df.at[idx, "eval_version"] = eval_version

            if entry is None:
                # Not part of this batch (skipped by --resume): keep the existing answer.
                if _row_already_done(row):
                    continue
                df.at[idx, "generation_status"] = "error"
                df.at[idx, "error_message"]     = "missing"
                df.at[idx, "model_answer"]      = ""
                continue

            res   = (entry.get("result") if isinstance(entry, dict)
                     else getattr(entry, "result", None))
            rtype = ((res.get("type") if isinstance(res, dict) else getattr(res, "type", None))
                     if res is not None else None)

            if rtype != "succeeded":
                err = ((res.get("error") if isinstance(res, dict)
                        else getattr(res, "error", None)) if res is not None else None)
                df.at[idx, "generation_status"] = "error"
                df.at[idx, "error_message"]     = f"{rtype or 'unknown'}: {err}"
                df.at[idx, "model_answer"]      = ""
                continue

            message = (res.get("message") if isinstance(res, dict)
                       else getattr(res, "message", None))
            text, thinking, _tools = _anthropic_split_blocks(message)
            text  = _strip_code_fence(text)
            usage = _anthropic_usage(message)
            stop  = ((message.get("stop_reason") if isinstance(message, dict)
                      else getattr(message, "stop_reason", "")) or "")

            # As in the real-time path, no visible text means 'empty', so --resume retries it.
            has_answer = bool(text.strip())
            df.at[idx, "generation_status"] = "success" if has_answer else "empty"
            df.at[idx, "model_answer"]      = text
            df.at[idx, "error_message"]     = ("" if has_answer else
                                               (f"incomplete:{stop}" if stop == "max_tokens"
                                                else "empty model_answer"))
            df.at[idx, "reasoning"]        = (thinking or "")[:_XLSX_CELL_CAP]
            df.at[idx, "input_tokens"]     = usage["input_tokens"]
            df.at[idx, "output_tokens"]    = usage["output_tokens"]
            df.at[idx, "reasoning_tokens"] = usage["reasoning_tokens"]
            df.at[idx, "total_tokens"]     = usage["total_tokens"]

        _save_xlsx(df, out_file)
        st    = df["generation_status"].astype(str)
        n_ok  = int((st == "success").sum())
        n_emp = int((st == "empty").sum())
        n_err = int((st == "error").sum())
        print(f"  [{eval_version}] {n_ok} success, {n_emp} empty, {n_err} errors -> {out_file}")
        _save_metadata(df, eval_version, out_file, args, elapsed=0.0)


# Entry point
def main() -> None:
    args = parse_args()

    # --collect-batch: use the provider/model recorded at submission unless
    # --provider / --model-name are passed explicitly.
    if args.collect_batch and args.batch_info_file and args.batch_info_file.exists():
        _info = json.loads(args.batch_info_file.read_text(encoding="utf-8"))
        if args.provider is None and _info.get("provider"):
            args.provider = _info["provider"]
        if "model" in _info and args.model_name == "gpt-4.1":
            # only override the default; an explicit --model-name always wins
            args.model_name = _info["model"]
        # restore the submit-time effort so the metadata matches what was sent
        if _info.get("reasoning_effort") not in (None, "N/A") and args.reasoning_effort == "low":
            args.reasoning_effort = _info["reasoning_effort"]
        # restore the thinking settings too; _safe_model() puts the effort in output filenames
        if _info.get("anthropic_thinking") and not args.anthropic_thinking:
            args.anthropic_thinking = True
        # only the fixed-budget mode needs the budget restored
        if _info.get("anthropic_thinking_mode", "budget") == "budget":
            _tb = _info.get("thinking_budget_tokens")
            if isinstance(_tb, int) and _tb > 0 and not args.reasoning_max_tokens:
                args.reasoning_max_tokens = _tb
        # the omega variants folder decides row order, so reuse the submit-time one
        if _info.get("omega_variants_dir") and not _flag_given("--omega-variants-dir"):
            args.omega_variants_dir = _info["omega_variants_dir"]

    args._argv = sys.argv[1:]  # lets _anthropic_sampler tell explicit values from defaults

    provider = resolve_provider(args)
    args._provider = provider  # for metadata/batch-info; not a CLI arg
    print(f"Provider     : {provider}")

    if provider == "anthropic":
        # --reasoning-effort does nothing on Anthropic without --anthropic-thinking
        if _flag_given("--reasoning-effort") and not args.anthropic_thinking:
            print(f"[NOTE] --reasoning-effort {args.reasoning_effort} is IGNORED on "
                  "Anthropic unless --anthropic-thinking is also passed. This run will "
                  "be a plain (non-thinking) sampling run, and the output filenames "
                  "will NOT carry an '_effort-*' suffix.")
        # Printed here because constraint datasets return early via run_constraints_openai.
        _mode = _anthropic_thinking_mode(args)
        if _mode == "adaptive":
            print(f"Thinking     : ADAPTIVE, effort={_anthropic_effort(args)} - Claude "
                  f"allocates thinking vs. answer itself within max_tokens="
                  f"{args.max_output_tokens} (no budget split imposed)")
            if _anthropic_effort(args) in ("xhigh", "max") \
                    and "opus" not in args.model_name.lower():
                print(f"[WARN] effort='{_anthropic_effort(args)}' is Opus-only; Sonnet "
                      "accepts low/medium/high and may reject this request.")
        elif _mode == "budget":
            _b = _anthropic_thinking_budget(args)
            print(f"Thinking     : fixed budget_tokens={_b} (deprecated form, selected "
                  f"by --reasoning-max-tokens), max_tokens={args.max_output_tokens} "
                  f"total -> {args.max_output_tokens - _b} token(s) left for the answer")
        # Claude 4.5+ rejects both samplers together; report which one is sent.
        if not args.anthropic_thinking:
            _s = _anthropic_sampler(args)
            print(f"Sampler      : {_s}="
                  f"{args.temperature if _s == 'temperature' else args.top_p} "
                  f"(Anthropic accepts only one of temperature/top_p; the other is "
                  f"not sent)")
            if _flag_given("--temperature") and _flag_given("--top-p"):
                print("[WARN] you passed BOTH --temperature and --top-p; Anthropic "
                      "rejects requests carrying both, so only --temperature is sent.")

    if args.dataset_name == "omega":
        set_omega_variants_dir(args.omega_variants_dir)
        print(f"OMEGA files  : Omega-Symbolic/{args.omega_variants_dir}/")
    dataset_cfg = DATASET_CONFIGS[args.dataset_name]
    if args.id_column is None:
        args.id_column = dataset_cfg.get("id_column", "ID")

    # --retry-errors-only only makes sense with --resume, since otherwise the output
    # files are rebuilt from source.
    if args.retry_errors_only and not args.resume:
        print("[ERROR] --retry-errors-only requires --resume (it selects which "
              "existing rows to retry).")
        sys.exit(1)
    # The Batch API always submits every loaded row, so it cannot be combined either.
    if args.retry_errors_only and args.use_batch_api:
        print("[ERROR] --retry-errors-only is a real-time-only feature; the Batch "
              "API submits every row. Drop --use-batch-api.")
        sys.exit(1)

    # --hosted-tools uses OpenAI's server-side code_interpreter (native OpenAI only).
    if args.hosted_tools and provider != "openai":
        print("[ERROR] --hosted-tools uses OpenAI's server-side code_interpreter and "
              "requires --provider openai (not available via OpenRouter or the native "
              "Anthropic API; on Anthropic use the local python tool instead).")
        sys.exit(1)

    # --anthropic-thinking only affects native Anthropic requests.
    if args.anthropic_thinking and provider != "anthropic":
        print("[WARN] --anthropic-thinking only applies to --provider anthropic; "
              f"ignoring it for provider '{provider}'. (For OpenAI reasoning models "
              "use --reasoning-effort; for OpenRouter use --reasoning-max-tokens.)")
        args.anthropic_thinking = False

    # Claude on OpenRouter has no batch endpoint; stop early instead of failing in submit_batch().
    if args.use_batch_api and provider == "openrouter" and _looks_anthropic(args.model_name):
        print("[ERROR] OpenRouter does not expose a Batch API for Claude models. "
              "Re-run with --provider anthropic (and a bare model name, e.g. "
              f"'{args.model_name.split('/')[-1]}') plus ANTHROPIC_API_KEY to use "
              "Anthropic's native Message Batches API.")
        sys.exit(1)

    # --noop-only implies --eval-noop
    if args.noop_only:
        args.eval_noop = True

    # Validate NoOp support before doing any I/O
    if args.eval_noop:
        _validate_noop_support(args.dataset_name)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    client = build_client(provider, args)  # may also normalise args.model_name

    # Agentic mode is on by default for AGENTIC_DATASETS; --hosted-tools implies it.
    args._agentic = (args.agentic or args.hosted_tools
                     or (is_agentic(args.dataset_name) and not args.no_agentic))
    if args._agentic and args.use_batch_api:
        print("[WARN] agentic mode uses tool calls and cannot run "
              "through the one-shot chat Batch API - disabling --use-batch-api for this run.")
        args.use_batch_api = False
    if args._agentic:
        _no_ban_ds = bool(CONSTRAINT_DATASETS.get(args.dataset_name, {}).get("no_ban", False))
        if args.hosted_tools:
            print("Agentic      : ENABLED - HOSTED code_interpreter "
                  "(OpenAI sandbox, full library access, prompt-only ban)")
        elif _no_ban_ds:
            print(f"Agentic      : ENABLED (tools={list(TOOL_IMPLS)}, "
                  f"max_steps={args.agentic_max_steps}, ban=NONE - free tool)")
        else:
            print(f"Agentic      : ENABLED (tools={list(TOOL_IMPLS)}, "
                  f"max_steps={args.agentic_max_steps}, "
                  f"ban={'prompt-only' if args.soft_ban else 'enforced'})")

    # Collect-batch-only mode
    if args.collect_batch:
        if args.dataset_name in CONSTRAINT_DATASETS:
            info  = json.loads(args.batch_info_file.read_text(encoding="utf-8"))
            batch = _batch_retrieve(client, args, info["batch_id"])
            print(f"Batch {info['batch_id']} status: {_batch_status(batch)}")
            if _batch_status(batch) == "completed":
                loaded, output_files = build_constraint_loaded(args)
                _collect_batch_results(client, batch, info, loaded, output_files, args)
            else:
                print(f"  not complete.{_batch_progress_line(batch)}")
            return
        collect_batch_cmd(args, client)
        return

    if args.dataset_name in CONSTRAINT_DATASETS:
        run_constraints_openai(args, client)
        return

    print(f"Dataset      : {args.dataset_name}")
    print(f"Model        : {args.model_name}")
    print(f"NoOp         : {'ENABLED' if args.eval_noop else 'disabled'}")
    if args.all_variants:
        print("All variants : ENABLED (every symbolic combination per source)")
    _tmode = _anthropic_thinking_mode(args)
    if is_reasoning_model(args.model_name):
        print(f"Mode         : reasoning model (reasoning_effort={args.reasoning_effort})")
    elif _tmode == "adaptive":
        print(f"Mode         : Anthropic adaptive thinking "
              f"(effort={_anthropic_effort(args)}, max_tokens={args.max_output_tokens}; "
              f"temperature/top-p not sent)")
    elif _tmode == "budget":
        print(f"Mode         : Anthropic thinking, fixed budget "
              f"(budget_tokens={_anthropic_thinking_budget(args)}, "
              f"max_tokens={args.max_output_tokens}; temperature/top-p not sent)")
    else:
        print(f"Temp / Top-p : {args.temperature} / {args.top_p}")

    # Resolve sample IDs
    print("\nResolving sample IDs...")
    chosen_ids = load_or_generate_ids(args, dataset_cfg)
    seed       = getattr(args, "_seed_used", args.sample_seed)
    n_tag      = f"_n{len(chosen_ids)}_seed{seed}"
    safe_model = _safe_model(args)

    if args.save_sample_ids_only:
        print("--save-sample-ids-only: done. Exiting.")
        return

    # Decide which versions to run
    if args.versions:
        versions_to_run = list(args.versions)   # explicit override
    elif args.noop_only:
        versions_to_run = list(_NOOP_VERSIONS)
    else:
        versions_to_run = list(_BASE_VERSIONS)
        if args.eval_noop:
            versions_to_run += list(_NOOP_VERSIONS)

    # Build output paths
    output_files: Dict[str, Path] = {}
    for v in versions_to_run:
        p = args.output_dir / args.dataset_name / v / f"{args.dataset_name}_{v}_{safe_model}{n_tag}_answers.xlsx"
        p.parent.mkdir(parents=True, exist_ok=True)
        output_files[v] = p

    print("\nOutput files:")
    for v, p in output_files.items():
        print(f"  {v:20s} -> {p}")

    # Build sym_id_maps
    orig_ids_set = set(
        pd.read_excel(dataset_cfg["original"]["input_file"])
        [args.id_column].astype(str).unique()
    )
    sym_id_map      = _get_sym_id_map(args, dataset_cfg, args.id_column, orig_ids_set)
    noop_sym_id_map = (
        _build_noop_sym_id_map(args.dataset_name, args.id_column, orig_ids_set)
        if args.eval_noop else None
    )

    # Load all versions
    print("\nLoading datasets...")
    loaded: Dict[str, Tuple[pd.DataFrame, str]] = {}
    for v in versions_to_run:
        this_map = (noop_sym_id_map if v == "noop_symbolic"
                    else sym_id_map if v == "symbolic"
                    else None)
        df, pcol = load_version(
            args.dataset_name, v, args.id_column, chosen_ids, seed,
            output_files[v], args.resume, this_map, args.all_variants,
        )
        loaded[v] = (df, pcol)

    print_cost_estimate(args, {v: len(df) for v, (df, _) in loaded.items()})

    # Run inference
    if args.use_batch_api:
        submit_batch(loaded, output_files, args, client)
    else:
        for v in versions_to_run:
            df, pcol = loaded[v]
            run_standard(df, pcol, v, output_files[v], args, client)

    if getattr(args, "dry_run", False):
        return
    print("\nAll done.")
    for v, p in output_files.items():
        print(f"  {v:20s} -> {p}")


# Constraint-grid support (condition sheets, one shared id set), generic over
# CONSTRAINT_DATASETS. Mirrors run_omega_constraints in hf_inference.py so outputs land
# in the same outputs/<dataset>/<cond>/ layout.

# Column aliases for sheets that do not use the 'id'/'question' names.
_CONSTRAINT_ID_ALIASES = ("id", "ID", "Id", "task_id", "base_ID", "problem_id")
_CONSTRAINT_Q_ALIASES  = ("question", "Question", "problem", "Problem", "prompt")


def _read_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def _read_constraint_sheet(path: Path, spec: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Read a condition sheet (.xlsx or .jsonl) and normalise its key columns to 'id' and 'question'."""
    spec = spec or {}
    path = Path(path)
    df = _read_jsonl(path) if path.suffix.lower() == ".jsonl" else pd.read_excel(path)

    # JSON-stringify list/dict cells (e.g. library_import_names) so to_excel works
    for col in df.columns:
        if df[col].map(lambda v: isinstance(v, (list, dict))).any():
            df[col] = df[col].map(
                lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
            )

    # id column
    id_field = spec.get("id_field")
    if id_field and id_field in df.columns:
        if id_field != "id":
            df = df.rename(columns={id_field: "id"})
    elif "id" not in df.columns:
        id_src = next((a for a in _CONSTRAINT_ID_ALIASES if a in df.columns), None)
        if id_src is None:
            raise ValueError(
                f"{path.name}: no id-like column found "
                f"(looked for {_CONSTRAINT_ID_ALIASES}); has {df.columns.tolist()}"
            )
        if id_src != "id":
            df = df.rename(columns={id_src: "id"})

    # question column
    q_field   = spec.get("question_field")
    q_choices = ([q_field] if q_field else []) + list(spec.get("question_fallbacks", []))
    if q_choices:
        chosen = next((c for c in q_choices if c in df.columns), None)
        if chosen is None:
            chosen = next((a for a in _CONSTRAINT_Q_ALIASES if a in df.columns), None)
        if chosen is None:
            raise ValueError(
                f"{path.name}: none of the question fields {q_choices} (nor aliases "
                f"{_CONSTRAINT_Q_ALIASES}) found; has {df.columns.tolist()}"
            )
        if chosen != "question":
            if "question" in df.columns:  # avoid a duplicate 'question' column
                df = df.drop(columns=["question"])
            df = df.rename(columns={chosen: "question"})
    elif "question" not in df.columns:
        q_src = next((a for a in _CONSTRAINT_Q_ALIASES if a in df.columns), None)
        if q_src is None:
            raise ValueError(
                f"{path.name}: no question-like column found "
                f"(looked for {_CONSTRAINT_Q_ALIASES}); has {df.columns.tolist()}"
            )
        if q_src != "question":
            df = df.rename(columns={q_src: "question"})
    return df


def _discover_constraint_sheets(spec: Dict[str, Any], cdir: Path) -> Dict[str, str]:
    """Return {condition_name: filename}, discovering files when spec['sheets'] == 'auto'."""
    sheets_spec = spec["sheets"]
    if sheets_spec == "auto":
        pattern = spec.get("glob", "*.xlsx")
        files = sorted(Path(cdir).glob(pattern))
        files = [f for f in files if not f.name.startswith("~$")]  # skip Excel lock files
        if not files:
            raise FileNotFoundError(
                f"--constraint-dir {cdir} contains no {pattern} files to use as conditions."
            )
        return {p.stem: p.name for p in files}
    return dict(sheets_spec)


# Older names kept as aliases
OMEGA_CONSTRAINT_SHEETS     = CONSTRAINT_DATASETS["omega_constraint"]["sheets"]
OMEGA_CONSTRAINT_CONDITIONS = list(OMEGA_CONSTRAINT_SHEETS)


def _stratified_ids(common: List[str], id2sub: Dict[str, str],
                    n: int, seed: int) -> List[str]:
    """Pick about n ids balanced across subsets (round-robin), deterministically."""
    rng = random.Random(seed)
    buckets: Dict[str, list] = {}
    for i in common:
        buckets.setdefault(id2sub.get(i, "?"), []).append(i)
    for k in buckets:
        buckets[k].sort()
        rng.shuffle(buckets[k])
    subs = sorted(buckets)
    out, idx = [], {k: 0 for k in subs}
    while len(out) < n and any(idx[k] < len(buckets[k]) for k in subs):
        for k in subs:
            if len(out) >= n:
                break
            if idx[k] < len(buckets[k]):
                out.append(buckets[k][idx[k]])
                idx[k] += 1
    return sorted(out)


def _resolve_constraint_ids(args, sheets: Dict[str, Path],
                            spec: Optional[Dict[str, Any]] = None) -> List[str]:
    """Return one shared id set across all conditions and save it for reuse.
    Uses --sample-ids-file if given, else subsamples the intersection, balanced by 'subset'.
    """
    if args.sample_ids_file and args.sample_ids_file.exists():
        ids = [str(i) for i in json.loads(
            args.sample_ids_file.read_text(encoding="utf-8"))["ids"]]
        print(f"  shared ids from {args.sample_ids_file.name}: {len(ids)}")
        args._n_used = len(ids)
        args._seed_used = args.sample_seed
        return ids

    idsets = [set(_read_constraint_sheet(p, spec)["id"].astype(str)) for p in sheets.values()]
    common = sorted(set.intersection(*idsets))

    if args.sample_n and args.sample_n < len(common):
        base_sheet = sheets.get("baseline") or next(iter(sheets.values()))
        bdf = _read_constraint_sheet(base_sheet, spec)
        if "subset" in bdf.columns:
            id2sub = dict(zip(bdf["id"].astype(str), bdf["subset"].astype(str)))
            common = _stratified_ids(common, id2sub, args.sample_n, args.sample_seed)
            dist: Dict[str, int] = {}
            for i in common:
                s = id2sub.get(i, "?")
                dist[s] = dist.get(s, 0) + 1
            print(f"  stratified {len(common)} ids across subsets: {dist}")
        else:
            common = sorted(random.Random(args.sample_seed).sample(common, args.sample_n))
            print(f"  random-sampled {len(common)} ids (no 'subset' column to stratify on)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = (args.output_dir /
           f"sample_ids_{args.dataset_name}_n{len(common)}_seed{args.sample_seed}.json")
    out.write_text(json.dumps({"dataset": args.dataset_name, "n": len(common),
                               "seed": args.sample_seed, "ids": common}, indent=2),
                   encoding="utf-8")
    print(f"  shared ids saved -> {out.name}")
    args._n_used = len(common)
    args._seed_used = args.sample_seed
    return common


def _sample_condition_rows(df: pd.DataFrame, args) -> pd.DataFrame:
    """Subsample each condition independently (unpaired datasets with disjoint ids)."""
    if args.sample_ids_file and args.sample_ids_file.exists():
        ids = {str(i) for i in json.loads(
            args.sample_ids_file.read_text(encoding="utf-8"))["ids"]}
        return df[df["id"].astype(str).isin(ids)].reset_index(drop=True)
    if args.sample_n and args.sample_n < len(df):
        pick = random.Random(args.sample_seed).sample(range(len(df)), args.sample_n)
        return df.iloc[sorted(pick)].reset_index(drop=True)
    return df.reset_index(drop=True)


# Older name kept as an alias
def _omega_resolve_ids(args, sheets):
    return _resolve_constraint_ids(args, sheets)


def build_constraint_loaded(args):
    """Return (loaded, output_files) keyed by condition for any CONSTRAINT_DATASETS entry.
    paired=True intersects ids across sheets; paired=False keeps each sheet's own ids.
    """
    spec      = CONSTRAINT_DATASETS[args.dataset_name]
    sheet_map = _discover_constraint_sheets(spec, args.constraint_dir)  # {cond: filename}
    all_conds = list(sheet_map)
    conds     = args.conditions or all_conds
    cdir      = args.constraint_dir
    paired    = spec.get("paired", True)

    sheets: Dict[str, Path] = {}
    for c in conds:
        if c not in sheet_map:
            raise ValueError(f"unknown condition '{c}' for {args.dataset_name}. Valid: {all_conds}")
        p = cdir / sheet_map[c]
        if not p.exists():
            if args.conditions:
                raise FileNotFoundError(f"missing sheet for condition '{c}': {p}")
            print(f"  [skip] no sheet for condition '{c}' in {cdir}")
            continue
        sheets[c] = p
    if not sheets:
        raise FileNotFoundError(f"no condition sheets found in {cdir}")

    safe = _safe_model(args)
    loaded: Dict[str, Tuple[pd.DataFrame, str]] = {}
    output_files: Dict[str, Path] = {}

    if paired:
        ids   = _resolve_constraint_ids(args, sheets, spec)  # one shared id set
        order = {i: k for k, i in enumerate(ids)}
        keep  = set(ids)
        n_tag = f"_n{len(ids)}_seed{args.sample_seed}"
    else:
        n_tag = f"_n{args.sample_n}_seed{args.sample_seed}"
        chosen_all: List[str] = []

    for c, p in sheets.items():
        out_file = (args.output_dir / args.dataset_name / c /
                    f"{args.dataset_name}_{c}_{safe}{n_tag}_answers.xlsx")
        out_file.parent.mkdir(parents=True, exist_ok=True)

        resumed = False
        if args.resume and out_file.exists():
            try:
                df = pd.read_excel(out_file)
                print(f"  [{c}] resuming from {out_file.name} ({len(df)} rows)")
                resumed = True
            except Exception as exc:
                print(f"  [{c}] existing {out_file.name} unreadable ({exc}); rebuilding from source")

        if args.resume and args.retry_errors_only and not resumed:
            raise FileNotFoundError(
                f"[{c}] --retry-errors-only but no existing output at {out_file}")

        if not resumed:
            df = _read_constraint_sheet(p, spec)  # normalises id/question columns
            df["id"] = df["id"].astype(str)
            if paired:
                df = df[df["id"].isin(keep)].copy()
                df["__o"] = df["id"].map(order)
                df = df.sort_values("__o").drop(columns="__o").reset_index(drop=True)
            else:
                df = _sample_condition_rows(df, args)
                if not paired:
                    chosen_all.extend(df["id"].astype(str).tolist())

        for col in ["prompt_used", "model_answer", "model_name", "dataset_name",
                    "eval_version", "generation_status", "error_message", "reasoning"]:
            df[col] = df[col].fillna("").astype(str) if col in df.columns else ""
        if "generation_seconds" not in df.columns:
            df["generation_seconds"] = 0.0
        else:
            # Batch-written sheets read back generation_seconds as int64; cast so --resume can
            # store floats (pandas >= 2.1).
            df["generation_seconds"] = pd.to_numeric(
                df["generation_seconds"], errors="coerce").fillna(0.0).astype(float)
        for _c in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
            if _c not in df.columns:
                df[_c] = 0

        loaded[c] = (df, "question")
        output_files[c] = out_file

    # sample metadata and id list (paired runs already saved theirs)
    if not paired:
        args._seed_used = args.sample_seed
        total = len(chosen_all) if chosen_all else sum(len(d) for d, _ in loaded.values())
        args._n_used = total
        if chosen_all:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            out = (args.output_dir /
                   f"sample_ids_{args.dataset_name}_n{total}_seed{args.sample_seed}.json")
            out.write_text(json.dumps({"dataset": args.dataset_name, "n": total,
                                       "seed": args.sample_seed, "ids": chosen_all}, indent=2),
                           encoding="utf-8")
            print(f"  chosen ids saved -> {out.name}")

    return loaded, output_files


# Older name kept as an alias
def build_omega_constraint_loaded(args):
    return build_constraint_loaded(args)


def run_constraints_openai(args, client) -> None:
    """Run constraint-grid datasets on OpenAI, OpenRouter or native Anthropic."""
    loaded, output_files = build_constraint_loaded(args)
    print(f"\n{args.dataset_name} conditions:")
    for c, (df, _) in loaded.items():
        print(f"  {c:14s} {len(df):4d} rows -> {output_files[c]}")
    print_cost_estimate(args, {c: len(df) for c, (df, _) in loaded.items()})
    if args.save_sample_ids_only:
        print("--save-sample-ids-only: done. Exiting.")
        return

    if args.use_batch_api:
        submit_batch(loaded, output_files, args, client)  # 50% cheaper; polls and collects
    else:
        for c, (df, pcol) in loaded.items():
            run_standard(df, pcol, c, output_files[c], args, client)
    if getattr(args, "dry_run", False):
        return  # _dry_run_report already printed everything
    print("\nAll done.")
    for c, p in output_files.items():
        print(f"  {c:14s} -> {p}")


# Older name kept as an alias
def run_omega_constraints_openai(args, client):
    return run_constraints_openai(args, client)


if __name__ == "__main__":
    main()