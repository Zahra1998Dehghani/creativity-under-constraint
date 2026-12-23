#!/usr/bin/env python3
"""
Compare the two datasets with their recorded fingerprints: the first 16 hex digits
of the SHA-256 hash over all rows of the 8 subsets.

Usage:
  python fingerprint.py <folder>/upload     # a local build
  python fingerprint.py --hub               # the datasets on Hugging Face
"""
import argparse, hashlib, json, os, sys

SUBSETS = ["baseline", "length", "method", "char", "length_method", "length_char", "method_char",
           "length_method_char"]
EXPECTED = {"OMEGA-Constraint": "6591fb3c69acb6dc", "Omni-MATH-Constraint": "b9614fd75a515480"}


def rows(name, subset, folder):
    if folder is None:
        from datasets import load_dataset
        yield from load_dataset(f"FunAILab/{name}", subset, split="test")
    else:
        import pyarrow.parquet as pq
        yield from pq.read_table(os.path.join(folder, name, "data", subset, "test.parquet")).to_pylist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="the upload folder of a local build")
    ap.add_argument("--hub", action="store_true", help="check the datasets on Hugging Face")
    a = ap.parse_args()
    if a.hub == bool(a.folder):
        ap.error("give either a folder or --hub")
    ok = True
    for name, expected in EXPECTED.items():
        h, n = hashlib.sha256(), 0
        for subset in SUBSETS:
            for r in rows(name, subset, a.folder):
                h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode()); n += 1
        got = h.hexdigest()[:16]
        ok &= got == expected
        print(f"{name}: {n} rows, fingerprint {got}  " + ("OK" if got == expected else f"DIFFERENT (expected {expected})"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
