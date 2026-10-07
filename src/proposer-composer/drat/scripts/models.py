#!/usr/bin/env python3
"""Proposer and composer models of the harness, read by the launchers.

Usage:
    python drat/scripts/models.py hf q17            -> Qwen/Qwen3-1.7B
    python drat/scripts/models.py ckpt sm135        -> drat/models/smollm135_drat_ce
    python drat/scripts/models.py tags              -> all proposer tags
"""
from __future__ import annotations

import sys

# tag -> hf id, regime (full | lora), tuned checkpoint, extra omega_sketch.py
#        flags (drat_sketch.sbatch reads only --thinking), label
PROPOSERS = {
    "sm135":      ("HuggingFaceTB/SmolLM-135M",            "full", "drat/models/smollm135_drat_ce",
                   "--base",       "SmolLM-135M"),
    "gpt2":       ("gpt2",                                  "full", "drat/models/gpt2_drat_ce",
                   "--base",       "GPT-2"),
    "gpt2_genre": ("pranavpsv/gpt2-genre-story-generator",  "full", "drat/models/gpt2-genre-story-generator_ce",
                   "--base --allow-empty-frac 1.01 --suppress-added-specials", "GPT-2 genre-story"),
    "olmo1b":     ("allenai/OLMo-2-0425-1B-Instruct",       "lora", "drat/models/olmo2_1b_drat_ce_lora",
                   "",             "OLMo-2-1B"),
    "q17":        ("Qwen/Qwen3-1.7B",                       "lora", "drat/models/qwen3_1.7b_drat_ce_lora",
                   "",             "Qwen3-1.7B"),
    "sm3":        ("HuggingFaceTB/SmolLM3-3B",              "lora", "drat/models/SmolLM3-3B_ce_lora",
                   "",             "SmolLM3-3B"),
    "sm3t":       ("HuggingFaceTB/SmolLM3-3B",              "lora", "drat/models/SmolLM3-3B_ce_lora",
                   "--thinking 1", "SmolLM3-3B (thinking)"),
    "phi4mi":     ("microsoft/Phi-4-mini-instruct",         "lora", "drat/models/Phi-4-mini-instruct_ce_lora",
                   "",             "Phi-4-mini"),
    "phi4mr":     ("microsoft/Phi-4-mini-reasoning",        "lora", "drat/models/phi4_mini_reasoning_drat_ce_lora",
                   "",             "Phi-4-mini-reasoning"),
}

# tag -> hf id, self-proposal adapter (from train_self_adapter.sbatch), label
COMPOSERS = {
    "olmo32": ("allenai/OLMo-2-0325-32B-Instruct", "drat/models/olmo2_32b_drat_ce_lora", "OLMo-2-32B"),
    "qwen32": ("Qwen/Qwen3-32B",                   "drat/models/qwen3_32b_drat_ce_lora", "Qwen3-32B"),
}

# proposers with their own checkpoint (sm3t uses the sm3 adapter)
TRAINED = [t for t in PROPOSERS if t != "sm3t"]

MODES = ["plain", "ssot", "ce"]


def proposer(tag):
    hf, regime, ckpt, flags, label = PROPOSERS[tag]
    return {"hf": hf, "regime": regime, "ckpt": ckpt, "flags": flags, "label": label}


def composer(tag):
    hf, ckpt, label = COMPOSERS[tag]
    return {"hf": hf, "ckpt": ckpt, "label": label}


def main(argv):
    if len(argv) == 1 and argv[0] == "tags":
        print(" ".join(PROPOSERS))
    elif len(argv) == 1 and argv[0] == "trained":
        print(" ".join(TRAINED))
    elif len(argv) == 1 and argv[0] == "composers":
        print(" ".join(COMPOSERS))
    elif len(argv) == 2:
        field, tag = argv
        if tag not in PROPOSERS and tag not in COMPOSERS:
            sys.exit(f"unknown model tag {tag!r}; known: {' '.join(list(PROPOSERS) + list(COMPOSERS))}")
        print((proposer(tag) if tag in PROPOSERS else composer(tag))[field])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
