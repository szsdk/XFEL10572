"""Verify two release manifests and compare any differently encoded Parquet tables."""

import argparse
from pathlib import Path

import polars as pl
from inventory import sha


def checked_manifest(release):
    files = {}
    for line in (release / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if sha(release / name) != expected:
            raise ValueError(f"{release / name} differs from its manifest")
        files[name] = expected
    return files


def compare(reference, replica):
    left = checked_manifest(reference)
    right = checked_manifest(replica)
    if left.keys() != right.keys():
        raise ValueError("Release file lists differ")
    for name in left:
        if left[name] == right[name]:
            continue
        if not name.endswith(".parquet") or name == "baseline.parquet":
            raise ValueError(f"{name} differs from reference")
        original = pl.read_parquet(reference / name)
        rebuilt = pl.read_parquet(replica / name)
        if rebuilt.schema != original.schema or not rebuilt.equals(original):
            raise ValueError(f"{name} differs in schema, values or order")
        print(f"{name} has identical table content with different Parquet encoding")
    print(f"Verified {len(left)} products in each release.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replica", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.replica)
