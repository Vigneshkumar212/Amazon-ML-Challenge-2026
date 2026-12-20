"""Macro F0.5 exactly as described in the problem statement, plus the shared validation split.

Per S1 entity:
  - no true matches: 1.0 if prediction empty else 0.0
  - otherwise P = |pred ∩ true| / |pred|, R = |pred ∩ true| / |true|,
    F0.5 = 1.25 P R / (0.25 P + R)  (0 if nothing correct / nothing predicted)
Averaged over all S1 entities in the evaluation set.

Validation split (share with teammate): S1 entity is in validation iff
    zlib.crc32(entity_id) % 5 == 0    (~20% of S1 entities)
"""
import zlib

import polars as pl

from config import DATA, VAL_MOD


def is_val(entity_id: str) -> bool:
    return zlib.crc32(entity_id.encode()) % VAL_MOD == 0


def load_truth() -> pl.DataFrame:
    """Ground truth as (s1, truth: list[str])."""
    gt = pl.read_csv(DATA / "train" / "train_ground_truth.tsv", separator="\t",
                     quote_char=None, infer_schema=False)
    return gt.select(
        pl.col("source1_entity_id").alias("s1"),
        pl.col("matched_entity_ids").fill_null("").str.split(",")
        .list.eval(pl.element().filter(pl.element() != "")).alias("truth"),
    )


def val_mask(s1: pl.Series) -> pl.Series:
    return s1.map_elements(is_val, return_dtype=pl.Boolean)


def macro_f05(pred: pl.DataFrame, truth: pl.DataFrame) -> dict:
    """pred: (s1, pred: list[str]); truth: (s1, truth: list[str]).
    Evaluates over the S1 entities in `truth` (missing predictions count as empty)."""
    df = truth.join(pred, on="s1", how="left").with_columns(
        pl.col("pred").fill_null(pl.lit([], dtype=pl.List(pl.String))))
    df = df.with_columns(
        pl.col("truth").list.len().alias("nt"),
        pl.col("pred").list.len().alias("np"),
        pl.col("pred").list.set_intersection(pl.col("truth")).list.len().alias("tp"),
    )
    p = pl.col("tp") / pl.col("np")
    r = pl.col("tp") / pl.col("nt")
    f = (pl.when(pl.col("nt") == 0).then((pl.col("np") == 0).cast(pl.Float64))
         .when(pl.col("tp") == 0).then(0.0)
         .otherwise(1.25 * p * r / (0.25 * p + r)))
    df = df.with_columns(f.alias("f"))
    single = df.filter(pl.col("nt") == 0)
    multi = df.filter(pl.col("nt") > 0)
    return {
        "macro_f05": df["f"].mean(),
        "n": df.height,
        "singleton_score": single["f"].mean() if single.height else None,
        "nonsingleton_score": multi["f"].mean(),
        "pair_precision": df["tp"].sum() / max(df["np"].sum(), 1),
        "pair_recall": df["tp"].sum() / max(df["nt"].sum(), 1),
    }


if __name__ == "__main__":
    # sanity check against the worked example in the PDF (expected 0.714)
    t = pl.DataFrame({"s1": ["S1-00001"], "truth": [["S2-00047", "S3-00812"]]})
    p = pl.DataFrame({"s1": ["S1-00001"], "pred": [["S2-00047", "S2-00193", "S3-00812"]]})
    print(macro_f05(p, t))
