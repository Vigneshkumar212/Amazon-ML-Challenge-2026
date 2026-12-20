"""v3: extra candidate channel for "hard" query records that the main blocking often misses
(error analysis: 47% of blocking misses had an empty address; others were web-domain names or
Indic-script names).

Hard query = empty address  OR  domain-like name (single long token / web suffix)  OR  script name.
For those only, search S1 (same country) by TF-IDF over character 3-grams of the space-free core
name (catches "markexports.com" -> "Mark Exports", transliteration variants, word splits).
New pairs get the same blocking scores as main pairs (name_cos, addr_cos, pre) plus the char
cosine `nc_cos` and flag `extra=1`; the 3 best new pairs per query are kept.

Writes work/{split}_cand_v3.parquet = main candidates ∪ extra candidates, with ranks recomputed
over the union.  Run from the repo root:  python code/business_entity_resolution/src/blocking_extra.py train test
"""
import gc
import sys
import time

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

from blocking import _combine, _rowdot, _topk, _vectorizers
from config import CAND_NAME, MAIN_CAND, SRC_TAG, WORK

K_CHAR = 10
KEEP_EXTRA = 3
CHAR_MAX_DF = 0.01


def hard_mask() -> pl.Expr:
    return ((pl.col("addr") == "")
            | ((pl.col("name_core").str.count_matches(" ") == 0) & (pl.col("name_ns").str.len_chars() >= 10))
            | pl.col("name").str.contains(r"\b(?:com|www|net|org|in|co in)$")
            | (pl.col("script") == 1))


def extra_country(s1: pl.DataFrame, q: pl.DataFrame) -> pl.DataFrame:
    hard = q.filter(hard_mask())
    name_vec, addr_vec = _vectorizers()
    R_name = name_vec.fit_transform(s1["name_core"].to_list())
    R_addr = addr_vec.fit_transform(s1["addr"].to_list())
    R_comb = _combine(R_name, R_addr)
    Q_name = name_vec.transform(hard["name_core"].to_list())
    Q_addr = addr_vec.transform(hard["addr"].to_list())
    Q_comb = _combine(Q_name, Q_addr)
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), max_df=CHAR_MAX_DF,
                               sublinear_tf=True, dtype=np.float32)
    R_char = char_vec.fit_transform(s1["name_ns"].to_list())
    Q_char = char_vec.transform(hard["name_ns"].to_list())
    qi, ri, nc = _topk(Q_char, R_char.T.tocsr(), K_CHAR)
    ri = ri.astype(np.int64)
    pairs = pl.DataFrame({"qi": qi, "ri": ri, "nc_cos": nc.astype(np.float32)}).with_columns(
        pl.Series("name_cos", _rowdot(Q_name, R_name, qi, ri)),
        pl.Series("addr_cos", _rowdot(Q_addr, R_addr, qi, ri)),
        pl.Series("pre", _rowdot(Q_comb, R_comb, qi, ri)),
    )
    return pairs.with_columns(
        hard["entity_id"].gather(pairs["qi"]).alias("qid"),
        s1["entity_id"].gather(pairs["ri"]).alias("s1"),
    ).select("qid", "s1", "name_cos", "addr_cos", "pre", "nc_cos"), hard.height


def run(split: str):
    t0 = time.time()
    if (WORK / f"{split}_{CAND_NAME}.parquet").exists():   # never overwrite previous results
        print(f"{split}: {CAND_NAME} already exists, skipping"); return
    cols = ["entity_id", "country", "name", "name_core", "name_ns", "addr", "script"]
    s1_path = WORK / f"{split}_s1{SRC_TAG}.parquet"
    q_paths = [WORK / f"{split}_s2{SRC_TAG}.parquet", WORK / f"{split}_s3{SRC_TAG}.parquet"]
    countries = pl.scan_parquet(s1_path).select("country").unique().collect()["country"].sort().to_list()
    extra = []
    for country in countries:
        s1 = pl.scan_parquet(s1_path).select(cols).filter(pl.col("country") == country).collect()
        q = pl.scan_parquet(q_paths).select(cols).filter(pl.col("country") == country).collect()
        e, n_hard = extra_country(s1, q)
        extra.append(e)
        print(f"{split} {country}: hard queries {n_hard:,} -> {e.height:,} char pairs "
              f"({time.time() - t0:.0f}s)", flush=True)
        del s1, q; gc.collect()
    extra = pl.concat(extra)
    main = pl.read_parquet(WORK / f"{split}_{MAIN_CAND}.parquet")
    # keep only genuinely new pairs, best KEEP_EXTRA per query by char cosine
    extra = (extra.join(main.select("qid", "s1"), on=["qid", "s1"], how="anti")
             .with_columns(pl.col("nc_cos").rank("ordinal", descending=True).over("qid").alias("_r"))
             .filter(pl.col("_r") <= KEEP_EXTRA).drop("_r")
             .with_columns(pl.lit(1, pl.Int8).alias("extra")))
    main = main.drop("name_rank", "addr_rank", "pre_rank").with_columns(
        pl.lit(None, pl.Float32).alias("nc_cos"), pl.lit(0, pl.Int8).alias("extra"))
    cand = pl.concat([main, extra.select(main.columns)], how="vertical_relaxed")
    cand = cand.with_columns(
        pl.col("name_cos").rank("ordinal", descending=True).over("qid").alias("name_rank"),
        pl.col("addr_cos").rank("ordinal", descending=True).over("qid").alias("addr_rank"),
        pl.col("pre").rank("ordinal", descending=True).over("qid").alias("pre_rank"),
    )
    cand.write_parquet(WORK / f"{split}_{CAND_NAME}.parquet")
    print(f"{split}: +{extra.height:,} extra pairs, total {cand.height:,} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    for split in sys.argv[1:] or ["train"]:
        run(split)
