"""Step 1: normalise all source files and cache them as parquet in work/.

Run from the repo root:  python code/business_entity_resolution/src/prepare.py
"""
import sys
import time

import polars as pl

from config import DATA, SRC_TAG, WORK
from normalize import normalize


def read_source(split: str, src: int) -> pl.DataFrame:
    return pl.read_csv(DATA / split / f"{split}_source{src}.tsv", separator="\t",
                       quote_char=None, infer_schema=False)


def main(splits=("train", "test")):
    WORK.mkdir(parents=True, exist_ok=True)
    for split in splits:
        for src in (1, 2, 3):
            out = WORK / f"{split}_s{src}{SRC_TAG}.parquet"
            if out.exists():
                print("exists", out.name); continue
            t = time.time()
            df = normalize(read_source(split, src)).with_columns(pl.lit(src, pl.Int8).alias("src"))
            df.write_parquet(out)
            print(f"{split} s{src}: {df.height:,} rows in {time.time() - t:.0f}s", flush=True)
            del df


if __name__ == "__main__":
    main(sys.argv[1:] or ("train", "test"))
