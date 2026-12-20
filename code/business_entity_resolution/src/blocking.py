"""Step 2: candidate generation (blocking).

Each S2/S3 record ("query") belongs to at most one S1 entity, so we search from the query side:
for every query we find the top-k most similar S1 records *of the same country* by
  (a) combined: [name-word TF-IDF, address word+bigram TF-IDF] concatenated (equal weight)
  (b) address:  address word+bigram TF-IDF alone
Very common tokens (document frequency > MAX_DF of S1) are dropped: they carry little
signal and would make the sparse matrix product very slow.

The union of both top-k lists is scored with a cheap combined score and the best KEEP
candidates per query are kept. Output: work/{split}_cand.parquet with columns
  qid (S2/S3 id), s1 (S1 id), name_cos, addr_cos, name_rank, addr_rank, pre (combined score)

Run from the repo root:  python code/business_entity_resolution/src/blocking.py train
"""
import gc
import sys
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2norm
from sparse_dot_topn import sp_matmul_topn

from config import MAIN_CAND, SRC_TAG, WORK

K_COMB = 10          # top-k S1 per query by combined name+address vector
K_ADDR = 10          # top-k S1 per query by address vector alone
KEEP = 6             # candidates kept per query after combining
MAX_DF = 0.01        # drop features present in more than 1% of S1 records
CHUNK = 400_000      # queries per matrix-product chunk
THREADS = 11


def _vectorizers():
    name_vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", max_df=MAX_DF,
                               sublinear_tf=True, dtype=np.float32)
    addr_vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2),
                               max_df=MAX_DF, sublinear_tf=True, dtype=np.float32)
    return name_vec, addr_vec


def _topk(Q: sp.csr_matrix, R_T: sp.csr_matrix, k: int):
    """Top-k (query_row, ref_col, score) triples from Q @ R_T, computed in chunks."""
    rows, cols, vals = [], [], []
    for start in range(0, Q.shape[0], CHUNK):
        C = sp_matmul_topn(Q[start:start + CHUNK], R_T, top_n=k, threshold=0.01,
                           n_threads=THREADS, sort=True)
        C = C.tocoo()
        rows.append(C.row.astype(np.int64) + start); cols.append(C.col); vals.append(C.data)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def _rowdot(Q, R, qi, ri, batch=2_000_000):
    """Cosine (dot of L2-normalised rows) for explicit (qi, ri) index pairs."""
    out = np.empty(len(qi), dtype=np.float32)
    for s in range(0, len(qi), batch):
        a = Q[qi[s:s + batch]]; b = R[ri[s:s + batch]]
        out[s:s + batch] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return out


def _combine(N, A):
    """Equal-weight concatenation of name and address vectors, re-normalised."""
    return l2norm(sp.hstack([N * 0.5, A * 0.5]).tocsr())


def block_country(s1: pl.DataFrame, q: pl.DataFrame) -> pl.DataFrame:
    """Candidate pairs for one country."""
    name_vec, addr_vec = _vectorizers()
    R_name = name_vec.fit_transform(s1["name_core"].to_list())
    Q_name = name_vec.transform(q["name_core"].to_list())
    R_addr = addr_vec.fit_transform(s1["addr"].to_list())
    Q_addr = addr_vec.transform(q["addr"].to_list())
    R_comb = _combine(R_name, R_addr); Q_comb = _combine(Q_name, Q_addr)

    qc, rc, _ = _topk(Q_comb, R_comb.T.tocsr(), K_COMB)
    qa, ra, _ = _topk(Q_addr, R_addr.T.tocsr(), K_ADDR)
    pairs = pl.concat([
        pl.DataFrame({"qi": qc, "ri": rc.astype(np.int64)}),
        pl.DataFrame({"qi": qa, "ri": ra.astype(np.int64)}),
    ]).unique()
    qi = pairs["qi"].to_numpy(); ri = pairs["ri"].to_numpy()
    pairs = pairs.with_columns(
        pl.Series("name_cos", _rowdot(Q_name, R_name, qi, ri)),
        pl.Series("addr_cos", _rowdot(Q_addr, R_addr, qi, ri)),
        pl.Series("pre", _rowdot(Q_comb, R_comb, qi, ri)),
    )
    pairs = pairs.with_columns(
        pl.col("name_cos").rank("ordinal", descending=True).over("qi").alias("name_rank"),
        pl.col("addr_cos").rank("ordinal", descending=True).over("qi").alias("addr_rank"),
        pl.col("pre").rank("ordinal", descending=True).over("qi").alias("pre_rank"),
    ).filter(pl.col("pre_rank") <= KEEP)
    ids_q = q["entity_id"]; ids_r = s1["entity_id"]
    return pairs.with_columns(
        ids_q.gather(pairs["qi"]).alias("qid"),
        ids_r.gather(pairs["ri"]).alias("s1"),
    ).select("qid", "s1", "name_cos", "addr_cos", "name_rank", "addr_rank", "pre", "pre_rank")


def run(split: str):
    """Block one country at a time (only the needed columns in memory); each country's
    candidates are written to disk immediately, then merged into work/{split}_cand.parquet."""
    cols = ["entity_id", "country", "name_core", "addr"]
    s1_path = WORK / f"{split}_s1{SRC_TAG}.parquet"
    q_paths = [WORK / f"{split}_s2{SRC_TAG}.parquet", WORK / f"{split}_s3{SRC_TAG}.parquet"]
    countries = pl.scan_parquet(s1_path).select("country").unique().collect()["country"].sort().to_list()
    done = []
    for country in countries:
        part = WORK / f"{split}_{MAIN_CAND}_{country}.parquet"
        done.append(part)
        if part.exists():
            print(f"{split} {country}: exists, skipping"); continue
        t = time.time()
        s1 = pl.scan_parquet(s1_path).select(cols).filter(pl.col("country") == country).collect()
        q = pl.scan_parquet(q_paths).select(cols).filter(pl.col("country") == country).collect()
        cand = block_country(s1, q)
        cand.write_parquet(part)
        print(f"{split} {country}: S1 {s1.height:,}  queries {q.height:,}  "
              f"pairs {cand.height:,}  ({time.time() - t:.0f}s)", flush=True)
        del s1, q, cand; gc.collect()
    # queries whose country never appears in S1 get no candidates (none expected)
    pl.scan_parquet(done).sink_parquet(WORK / f"{split}_{MAIN_CAND}.parquet")


if __name__ == "__main__":
    for split in sys.argv[1:] or ["train"]:
        run(split)
