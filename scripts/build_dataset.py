#!/usr/bin/env python
"""Build the de-duplicated, capped, split study dataset from TON_IoT network flows.

Colab:
    python scripts/build_dataset.py --data-root "/content/drive/MyDrive/.../toniot" \
        --out "/content/drive/MyDrive/TON_IoT_study/toniot_nf_cap50k.parquet"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toniot_study.dataset import build_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="folder containing Network_dataset_*.csv (searched recursively)")
    ap.add_argument("--out", required=True, help="output .parquet path (a .meta.json is written next to it)")
    ap.add_argument("--cap", type=int, default=50_000, help="max distinct flows per class (default 50k)")
    ap.add_argument("--conflict-policy", choices=["keep", "drop", "majority"], default="keep",
                    help="vectors shared by several classes: keep all / drop / keep majority class only")
    ap.add_argument("--include-text", action="store_true",
                    help="also use free-text fields (dns_query, http_uri, ssl_subject, ...)")
    ap.add_argument("--chunksize", type=int, default=500_000)
    ap.add_argument("--max-files", type=int, default=0, help="only first N files (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build_dataset(a.data_root, a.out, cap=a.cap, conflict_policy=a.conflict_policy,
                  include_text=a.include_text, chunksize=a.chunksize, seed=a.seed, max_files=a.max_files)


if __name__ == "__main__":
    main()
