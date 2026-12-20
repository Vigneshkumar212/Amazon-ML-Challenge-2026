"""Learn a transliteration dictionary for Indic-script names from the TRAINING ground truth.

Many S2/S3 India names are English words written in Devanagari (बिल्डर्स = "builders").
After anyascii they become phonetic spellings ("bildrs") that string similarity handles
poorly. In training, such a record's matched S1 name almost always has the same number of
words, so we align words by position and keep mappings that are frequent (>= MIN_COUNT) and
consistent (>= MIN_SHARE of occurrences). The dictionary is then applied to every script
record (train and test). Only provided training data is used.

Run from the repo root (after prepare.py):
    python code/business_entity_resolution/src/translit_dict.py
"""
import json

import polars as pl

from config import SRC_TAG, WORK
from metric import load_truth
from normalize import normalize_names

DICT_PATH = WORK / "translit_dict.json"
MIN_COUNT = 2
MIN_SHARE = 0.5
NAME_COLS = ["name", "name_core", "name_alt", "name_pre", "name_ns"]


def learn() -> dict:
    truth = load_truth().explode("truth").drop_nulls().rename({"truth": "qid"})
    q = pl.concat([pl.read_parquet(WORK / f"train_s{i}{SRC_TAG}.parquet", columns=["entity_id", "name", "script"])
                   for i in (2, 3)]).filter(pl.col("script") == 1)
    s1 = pl.read_parquet(WORK / f"train_s1{SRC_TAG}.parquet", columns=["entity_id", "name"])
    d = (truth.join(q.rename({"entity_id": "qid", "name": "qn"}), on="qid")
         .join(s1.rename({"entity_id": "s1", "name": "sn"}), on="s1")
         .select(pl.col("qn").str.split(" ").alias("qt"), pl.col("sn").str.split(" ").alias("st"))
         .filter(pl.col("qt").list.len() == pl.col("st").list.len()))
    cnt = d.explode(["qt", "st"]).group_by("qt", "st").len()
    tot = cnt.group_by("qt").agg(pl.col("len").sum().alias("tot"))
    best = (cnt.join(tot, on="qt").sort("len", descending=True).group_by("qt").first()
            .filter((pl.col("len") >= MIN_COUNT) & (pl.col("len") / pl.col("tot") >= MIN_SHARE)
                    & (pl.col("qt") != pl.col("st"))))
    return dict(zip(best["qt"].to_list(), best["st"].to_list()))


def apply(df: pl.DataFrame, mapping: dict) -> pl.DataFrame:
    """Re-derive the name columns of script records after mapping their words."""
    scr = df.filter(pl.col("script") == 1)
    if scr.height == 0:
        return df
    mapped = scr.select(
        "entity_id",
        pl.col("name").str.split(" ").list.eval(pl.element().replace(mapping)).list.join(" ")
        .alias("business_name"))
    renamed = normalize_names(mapped).select("entity_id", *NAME_COLS)
    return df.update(renamed, on="entity_id")


def main():
    mapping = learn()
    DICT_PATH.write_text(json.dumps(mapping, ensure_ascii=False, indent=0))
    print(f"learned {len(mapping)} word mappings")
    for split in ("train", "test"):
        for src in (2, 3):
            path = WORK / f"{split}_s{src}{SRC_TAG}.parquet"
            df = pl.read_parquet(path)
            if "translit" in df.columns:
                continue
            df = apply(df, mapping).with_columns(pl.lit(1, pl.Int8).alias("translit"))
            df.write_parquet(path)
            print(f"applied to {path.name}")


def apply_saved(splits):
    """Apply the already-learned dictionary (no re-learning) to S2/S3 caches of the given splits."""
    mapping = json.loads(DICT_PATH.read_text())
    for split in splits:
        for src in (2, 3):
            path = WORK / f"{split}_s{src}{SRC_TAG}.parquet"
            df = pl.read_parquet(path)
            if "translit" in df.columns:
                print(f"{path.name}: already applied"); continue
            apply(df, mapping).with_columns(pl.lit(1, pl.Int8).alias("translit")).write_parquet(path)
            print(f"applied {len(mapping)} mappings to {path.name}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "apply":      # e.g.  translit_dict.py apply test
        apply_saved(sys.argv[2:])
    else:
        main()
