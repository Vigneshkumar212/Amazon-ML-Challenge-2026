"""Export pairs + raw record text for the cross-encoder (fine-tuned pretrained matcher) on Colab.

Selection rule (identical for train / validation / test so the feature is consistent):
  every query record's top-2 candidates by stage-1 probability p1.
Leakage control:
  ce_train  = queries that touch NO validation S1 and hash(qid) % 2 == 0 -> top-3 pairs + labels
              (the cross-encoder learns from these only)
  ce_infer  = top-2 pairs of (a) queries whose top-2 contains a "CE-validation" S1
              (= validation S1 with crc32 % 2 == 0, ~220k entities) and (b) queries in the other
              hash half that touch no validation S1 (stage-2 training rows)
              (never seen in CE training; keeps Colab inference small)
  ce_test   = all test queries -> top-2
Records are exported once as "name | address" raw text (the model learns its own normalisation).

Output folder: work/ce_export/  (upload this folder to Google Drive)
Run from the repo root:  python code/business_entity_resolution/src/export_ce.py
"""
import sys
import time
import zlib

import polars as pl

from config import DATA, WORK
from metric import load_truth, val_mask
from train import positives

OUT = WORK / "ce_export"
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)


def ranked(path):
    p = pl.read_parquet(path)
    return p.with_columns(pl.col("p1").rank("ordinal", descending=True).over("qid").alias("r"))


def raw_text(split, ids: pl.Series) -> pl.DataFrame:
    parts = []
    for s in (1, 2, 3):
        d = pl.read_csv(DATA / split / f"{split}_source{s}.tsv", separator="\t", quote_char=None,
                        infer_schema=False)
        d = d.filter(pl.col("entity_id").is_in(ids.implode()))
        parts.append(d.select("entity_id", (pl.col("business_name").fill_null("") + " | "
                                            + pl.col("business_address").fill_null("")).alias("text")))
    return pl.concat(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    truth = load_truth()
    truth = truth.with_columns(val_mask(truth["s1"]).alias("is_val"))
    val_s1 = truth.filter("is_val")["s1"].implode()
    pos = positives(truth)

    tr = ranked(WORK / "train_p1.parquet")
    touch = (tr.filter(pl.col("s1").is_in(val_s1)).select("qid").unique()
             .with_columns(pl.lit(True).alias("touch_val")))
    tr = tr.join(touch, on="qid", how="left").with_columns(pl.col("touch_val").fill_null(False))
    in_ce_train = (~pl.col("touch_val")) & (pl.col("qid").hash(seed=11) % 2 == 0)
    ce_train = (tr.filter(in_ce_train & (pl.col("r") <= 3))
                .join(pos, on=["qid", "s1"], how="left").with_columns(pl.col("y").fill_null(0))
                .select("qid", "s1", "y", "r"))
    ce_val_s1 = truth.filter("is_val").filter(
        pl.col("s1").map_elements(lambda x: zlib.crc32(x.encode()) % 2 == 0, return_dtype=pl.Boolean)
    )["s1"].implode()
    top2 = tr.filter(pl.col("r") <= 2)
    q_val = top2.filter(pl.col("s1").is_in(ce_val_s1)).select("qid").unique()
    q_s2 = tr.filter(~pl.col("touch_val") & (pl.col("qid").hash(seed=11) % 2 == 1)).select("qid").unique()
    ce_infer = top2.join(pl.concat([q_val, q_s2]).unique(), on="qid").select("qid", "s1", "r")
    ce_train.write_parquet(OUT / "ce_train_pairs.parquet")
    ce_infer.write_parquet(OUT / "ce_infer_train_pairs.parquet")
    log(f"ce_train {ce_train.height:,} pairs ({ce_train['y'].mean():.3f} pos) | "
        f"ce_infer_train {ce_infer.height:,} pairs")
    del tr, touch

    te = ranked(WORK / "test_p1.parquet").filter(pl.col("r") <= 2).select("qid", "s1", "r")
    te.write_parquet(OUT / "ce_test_pairs.parquet")
    log(f"ce_test {te.height:,} pairs")

    ids_tr = pl.concat([ce_train["qid"], ce_train["s1"], ce_infer["qid"], ce_infer["s1"]]).unique()
    raw_text("train", ids_tr).write_parquet(OUT / "records_train.parquet")
    log(f"records_train {ids_tr.len():,}")
    ids_te = pl.concat([te["qid"], te["s1"]]).unique()
    raw_text("test", ids_te).write_parquet(OUT / "records_test.parquet")
    log(f"records_test {ids_te.len():,}")
    for f in sorted(OUT.glob("*.parquet")):
        log(f"  {f.name}: {f.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
