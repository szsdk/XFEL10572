"""Combine completed MCMC chunk outputs with their stable frame metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from mc_spi._records_io import read_record_batch
import polars as pl


def _flatten(array, prefix: str = "") -> dict[str, object]:
    if array.dtype.names is None:
        if array.dtype.subdtype is not None:
            flat = array.reshape(len(array), -1)
            return {f"{prefix}{idx}": flat[:, idx] for idx in range(flat.shape[1])}
        return {prefix.rstrip("_"): array}
    columns: dict[str, object] = {}
    for name in array.dtype.names:
        columns.update(_flatten(array[name], f"{prefix}{name}_"))
    return columns


def combine(workdir: Path, *, allow_incomplete: bool = False) -> Path:
    chunks = sorted((workdir / "chunks").glob("chunk_*.parquet"))
    if not chunks:
        raise FileNotFoundError(f"No chunks in {workdir / 'chunks'}")
    frames: list[pl.DataFrame] = []
    missing: list[Path] = []
    for chunk in chunks:
        result_fn = (
            workdir / "output" / f"result_{chunk.stem.removeprefix('chunk_')}.parquet"
        )
        if not result_fn.is_file():
            missing.append(result_fn)
            continue
        metadata = pl.read_parquet(chunk)
        record = read_record_batch(str(result_fn))
        params = pl.DataFrame(_flatten(record.arrays["best_params"]))
        scores = pl.DataFrame({"max_score": record.arrays["score_max"]})
        if metadata.height != params.height:
            raise ValueError(
                f"row mismatch for {result_fn}: {metadata.height} != {params.height}"
            )
        frames.append(pl.concat((metadata, params, scores), how="horizontal"))
    if missing and not allow_incomplete:
        raise FileNotFoundError(
            f"{len(missing)} result chunks are missing; first: {missing[0]}"
        )
    if not frames:
        raise FileNotFoundError("No completed MCMC result chunks")
    output = workdir / ("combined_partial.parquet" if missing else "combined.parquet")
    pl.concat(frames, how="vertical").write_parquet(output, compression="zstd")
    print(
        f"Wrote {output}: {sum(frame.height for frame in frames)} frames; {len(missing)} missing chunks"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    combine(args.workdir.resolve(), allow_incomplete=args.allow_incomplete)


if __name__ == "__main__":
    main()
