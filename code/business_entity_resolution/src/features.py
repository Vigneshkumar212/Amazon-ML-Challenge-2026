"""Step 3: pairwise features for (query record, S1 candidate) pairs.

Feature groups
  name      fuzzy similarities between cleaned names (full, core, alt-name halves, no-space form)
  address   fuzzy similarities + house/plot number agreement
  blocking  TF-IDF cosines and ranks from the blocking step
  compete   how this S1 compares with the record's other candidates (a record matches <= 1 S1)
            and how this record compares with the S1's other candidate records
Country is deliberately NOT a feature (France is unseen in training).

Run from the repo root:  python code/business_entity_resolution/src/features.py train
"""
import sys
import time

import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.process import cpdist

from config import CAND_NAME, FEAT_DIR, SRC_TAG, WORK

REC_COLS = ["entity_id", "name", "name_core", "name_alt", "name_pre", "name_ns", "addr",
            "addr_nums", "script"]
CHUNK = 2_000_000
KEEP_FEAT = 5        # candidates per query that go to the model (by blocking pre_rank)
NSHARDS = 16
STRONG = 3.0         # hand score above which a candidate counts as "strong" for its S1
W = -1  # rapidfuzz workers: all cores


def _pd(a, b, scorer, **kw):
    """Element-wise similarity for two equal-length string lists, scaled to [0, 1]."""
    return (cpdist(a, b, scorer=scorer, workers=W, dtype=np.float32, **kw) / 100.0).astype(np.float32)


def _set_feats(a: pl.Series, b: pl.Series, prefix: str) -> dict:
    """Token-set overlap features between two space-separated token strings."""
    df = pl.DataFrame({"a": a.str.split(" ").list.eval(pl.element().filter(pl.element() != "")),
                       "b": b.str.split(" ").list.eval(pl.element().filter(pl.element() != ""))})
    df = df.with_columns(
        pl.col("a").list.unique().alias("a"), pl.col("b").list.unique().alias("b"))
    df = df.with_columns(
        pl.col("a").list.set_intersection("b").list.len().alias("i"),
        pl.col("a").list.set_union("b").list.len().alias("u"),
        pl.col("a").list.len().alias("na"), pl.col("b").list.len().alias("nb"))
    i = df["i"].to_numpy().astype(np.float32)
    na = df["na"].to_numpy().astype(np.float32); nb = df["nb"].to_numpy().astype(np.float32)
    u = df["u"].to_numpy().astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            f"{prefix}_jac": np.where(u > 0, i / u, np.nan).astype(np.float32),
            f"{prefix}_cont_q": np.where(na > 0, i / na, np.nan).astype(np.float32),  # share of query tokens in S1
            f"{prefix}_cont_s": np.where(nb > 0, i / nb, np.nan).astype(np.float32),  # share of S1 tokens in query
            f"{prefix}_ninter": i,
            f"{prefix}_nq": na, f"{prefix}_ns": nb,
        }


# ---------------------------------------------------------------- v3 detail features
# Error analysis showed the dataset's decoys are near-copies of a real business that differ in a
# house-number digit (D-86 vs D-87) or a name word / legal form, while true matches carry number
# noise of a different kind (0200 vs 200, 12823a vs 12823, 865 vs 1865, Twelfth vs 12th).
ORDINALS = {
    "fourth": "4th", "fifth": "5th", "sixth": "6th", "seventh": "7th", "eighth": "8th",
    "ninth": "9th", "tenth": "10th", "eleventh": "11th", "twelfth": "12th", "thirteenth": "13th",
    "fourteenth": "14th", "fifteenth": "15th", "sixteenth": "16th", "seventeenth": "17th",
    "eighteenth": "18th", "nineteenth": "19th", "twentieth": "20th", "thirtieth": "30th",
    "fortieth": "40th", "fiftieth": "50th", "sixtieth": "60th", "seventieth": "70th",
    "eightieth": "80th", "ninetieth": "90th", "hundredth": "100th",
}
LEGAL_CLASSES = {
    "private": r"pvt|private", "public": r"public", "ltd": r"ltd|limited", "llc": r"llc|l l c",
    "inc": r"inc|incorporated", "corp": r"corp|corporation", "co": r"co|company", "llp": r"llp",
    "plc": r"plc", "lp": r"lp|l p", "pllc": r"pllc", "pc": r"pc|p c", "sarl": r"sarl",
    "sas": r"sas|s a s", "sasu": r"sasu", "sa": r"sa|s a", "eurl": r"eurl", "sci": r"sci",
}


def _ordinals(a: pl.Expr) -> pl.Expr:
    for w, n in ORDINALS.items():
        a = a.str.replace_all(r"\b" + w + r"\b", n)
    return a


def _strip0(e: pl.Expr) -> pl.Expr:
    return e.str.replace(r"^0+(\d)", "$1")


def detail_features(df: pl.DataFrame) -> dict:
    """House-number, digit-run and legal-form features (vectorised with polars)."""
    d = df.select(
        _ordinals(pl.col("q_addr").fill_null("")).alias("qa"),
        _ordinals(pl.col("s_addr").fill_null("")).alias("sa"),
        pl.col("q_name").fill_null("").alias("qn"), pl.col("s_name").fill_null("").alias("sn"))
    d = d.with_columns(
        # first digit run (house / plot number) with leading zeros removed
        _strip0(pl.col("qa").str.extract(r"(\d+)", 1)).alias("hq"),
        _strip0(pl.col("sa").str.extract(r"(\d+)", 1)).alias("hs"),
        # first whole token containing a digit (keeps letter suffixes: 12823a, 1c)
        _strip0(pl.col("qa").str.extract(r"(\S*\d\S*)", 1)).alias("tq"),
        _strip0(pl.col("sa").str.extract(r"(\S*\d\S*)", 1)).alias("ts"),
        # all digit runs, zero-stripped, as sets
        pl.col("qa").str.extract_all(r"\d+").list.eval(_strip0(pl.element())).list.unique().alias("rq"),
        pl.col("sa").str.extract_all(r"\d+").list.eval(_strip0(pl.element())).list.unique().alias("rs"),
    )
    both = pl.col("hq").is_not_null() & pl.col("hs").is_not_null()
    eq = pl.col("hq") == pl.col("hs")
    nan = pl.lit(None, pl.Float32)
    d = d.with_columns(
        pl.col("hq").is_not_null().cast(pl.Float32).alias("hn_q_has"),
        pl.col("hs").is_not_null().cast(pl.Float32).alias("hn_s_has"),
        pl.when(both).then(eq.cast(pl.Float32)).otherwise(nan).alias("hn_eq"),
        pl.when(both).then((pl.col("tq") == pl.col("ts")).cast(pl.Float32)).otherwise(nan).alias("hn_tok_eq"),
        pl.when(both).then(((pl.col("hq").str.starts_with(pl.col("hs")) | pl.col("hs").str.starts_with(pl.col("hq"))) & ~eq)
                           .cast(pl.Float32)).otherwise(nan).alias("hn_prefix"),
        pl.when(both).then(((pl.col("hq").str.ends_with(pl.col("hs")) | pl.col("hs").str.ends_with(pl.col("hq"))) & ~eq)
                           .cast(pl.Float32)).otherwise(nan).alias("hn_suffix"),
        pl.when(both).then(((pl.col("hq").str.len_chars() == pl.col("hs").str.len_chars()) & ~eq)
                           .cast(pl.Float32)).otherwise(nan).alias("hn_samelen_diff"),
        pl.when(both).then((pl.col("hq").cast(pl.Float64, strict=False) - pl.col("hs").cast(pl.Float64, strict=False))
                           .abs().log1p().cast(pl.Float32)).otherwise(nan).alias("hn_logdiff"),
        pl.when(both).then(pl.col("rs").list.contains(pl.col("hq")).cast(pl.Float32)).otherwise(nan).alias("hn_q_in_s"),
        pl.when(both).then(pl.col("rq").list.contains(pl.col("hs")).cast(pl.Float32)).otherwise(nan).alias("hn_s_in_q"),
        pl.col("rq").list.set_intersection("rs").list.len().cast(pl.Float32).alias("_ri"),
        pl.col("rq").list.len().cast(pl.Float32).alias("runs_nq"),
        pl.col("rs").list.len().cast(pl.Float32).alias("runs_ns"),
    )
    f = {c: d[c].to_numpy() for c in ["hn_q_has", "hn_s_has", "hn_eq", "hn_tok_eq", "hn_prefix", "hn_suffix",
                                      "hn_samelen_diff", "hn_logdiff", "hn_q_in_s", "hn_s_in_q",
                                      "runs_nq", "runs_ns"]}
    ri = d["_ri"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        f["runs_cont_q"] = np.where(f["runs_nq"] > 0, ri / f["runs_nq"], np.nan).astype(np.float32)
        f["runs_cont_s"] = np.where(f["runs_ns"] > 0, ri / f["runs_ns"], np.nan).astype(np.float32)
    f["runs_extra_q"] = (f["runs_nq"] - ri).astype(np.float32)
    f["runs_extra_s"] = (f["runs_ns"] - ri).astype(np.float32)
    hq = d["hq"].fill_null("").to_list(); hs = d["hs"].fill_null("").to_list()
    lev = cpdist(hq, hs, scorer=Levenshtein.distance, workers=W).astype(np.float32)
    f["hn_lev"] = np.where(np.isnan(f["hn_eq"]), np.nan, lev).astype(np.float32)
    # legal forms: which classes each name mentions; conflicts when both state one
    lq = np.stack([d["qn"].str.contains(r"\b(?:" + p + r")\b").to_numpy() for p in LEGAL_CLASSES.values()], 1)
    ls = np.stack([d["sn"].str.contains(r"\b(?:" + p + r")\b").to_numpy() for p in LEGAL_CLASSES.values()], 1)
    nq, ns, common = lq.sum(1), ls.sum(1), (lq & ls).sum(1)
    f["legal_nq"] = nq.astype(np.float32); f["legal_ns"] = ns.astype(np.float32)
    f["legal_common"] = common.astype(np.float32)
    f["legal_conflict"] = ((nq > 0) & (ns > 0) & (common == 0)).astype(np.float32)
    keys = list(LEGAL_CLASSES)
    ipriv, ipub = keys.index("private"), keys.index("public")
    f["legal_pub_priv"] = ((lq[:, ipub] & ls[:, ipriv]) | (lq[:, ipriv] & ls[:, ipub])).astype(np.float32)
    return f


def featurize(pairs: pl.DataFrame, q: pl.DataFrame, s1: pl.DataFrame) -> pl.DataFrame:
    """pairs: qid, s1, blocking columns. q / s1: normalised records (REC_COLS)."""
    df = (pairs.join(q.select(REC_COLS).rename({c: f"q_{c}" for c in REC_COLS}),
                     left_on="qid", right_on="q_entity_id", how="left")
          .join(s1.select(REC_COLS).rename({c: f"s_{c}" for c in REC_COLS}),
                left_on="s1", right_on="s_entity_id", how="left"))
    g = lambda c: df[c].fill_null("").to_list()
    qn, sn = g("q_name"), g("s_name")
    qc, sc = g("q_name_core"), g("s_name_core")
    qalt, qpre = g("q_name_alt"), g("q_name_pre")
    qns, sns = g("q_name_ns"), g("s_name_ns")
    qa, sa = g("q_addr"), g("s_addr")

    f = {}
    # ---- names
    f["n_ratio"] = _pd(qc, sc, fuzz.ratio)
    f["n_tset"] = _pd(qc, sc, fuzz.token_set_ratio)
    f["n_tsort"] = _pd(qc, sc, fuzz.token_sort_ratio)
    f["n_partial"] = _pd(qc, sc, fuzz.partial_ratio)
    f["n_full_ratio"] = _pd(qn, sn, fuzz.ratio)
    f["n_ns_jw"] = _pd(qns, sns, JaroWinkler.normalized_similarity) * 100
    f["n_ns_ratio"] = _pd(qns, sns, fuzz.ratio)
    f["n_ns_partial"] = _pd(qns, sns, fuzz.partial_ratio)
    has_alt = df["q_name_alt"].fill_null("").ne("").to_numpy()
    alt_t = _pd(qalt, sc, fuzz.token_set_ratio); pre_t = _pd(qpre, sc, fuzz.token_set_ratio)
    f["n_alt_best"] = np.where(has_alt, np.maximum(alt_t, pre_t), f["n_tset"]).astype(np.float32)
    f["n_alt_worst"] = np.where(has_alt, np.minimum(alt_t, pre_t), f["n_tset"]).astype(np.float32)
    f["q_has_alt"] = has_alt.astype(np.float32)
    f["n_exact"] = (np.array(qc, dtype=object) == np.array(sc, dtype=object)).astype(np.float32)
    f.update(_set_feats(df["q_name_core"].fill_null(""), df["s_name_core"].fill_null(""), "nt"))
    f["q_script"] = df["q_script"].fill_null(0).to_numpy().astype(np.float32)
    f["n_len_q"] = np.array([len(x) for x in qns], dtype=np.float32)
    f["n_len_s"] = np.array([len(x) for x in sns], dtype=np.float32)
    # ---- addresses
    q_empty = np.array([x == "" for x in qa])
    f["a_empty"] = q_empty.astype(np.float32)
    for k, scorer in [("a_ratio", fuzz.ratio), ("a_tset", fuzz.token_set_ratio),
                      ("a_tsort", fuzz.token_sort_ratio), ("a_partial", fuzz.partial_ratio)]:
        v = _pd(qa, sa, scorer); v[q_empty] = np.nan; f[k] = v
    f.update(_set_feats(df["q_addr"].fill_null(""), df["s_addr"].fill_null(""), "at"))
    nums = _set_feats(df["q_addr_nums"].fill_null(""), df["s_addr_nums"].fill_null(""), "num")
    f.update(nums)
    f["num_conflict"] = ((nums["num_nq"] > 0) & (nums["num_ns"] > 0) & (nums["num_ninter"] == 0)).astype(np.float32)
    f["nt_extra_q"] = f["nt_nq"] - f["nt_ninter"]      # name words only in the query record
    f["nt_extra_s"] = f["nt_ns"] - f["nt_ninter"]      # name words only in the S1 record
    f["at_extra_q"] = f["at_nq"] - f["at_ninter"]
    f["at_extra_s"] = f["at_ns"] - f["at_ninter"]
    f.update(detail_features(df))
    # ---- blocking scores
    for c in ["name_cos", "addr_cos", "pre", "name_rank", "addr_rank", "pre_rank"]:
        f[c] = df[c].cast(pl.Float32).to_numpy()
    for c in ["nc_cos", "extra"]:
        if c in df.columns:
            f[c] = df[c].cast(pl.Float32).to_numpy()
    src = df["qid"].str.slice(0, 2).eq("S3").cast(pl.Float32).to_numpy()
    f["q_is_s3"] = src
    out = pl.DataFrame(f).with_columns(df["qid"], df["s1"])
    return out


def add_query_competition(feat: pl.DataFrame, score: str) -> pl.DataFrame:
    """Compare each pair's `score` with the other candidates of the same query record
    (a record matches at most one S1, so being the clear winner matters)."""
    s = pl.col(score)
    rank = s.rank("ordinal", descending=True).over("qid")
    second = s.sort(descending=True).get(1, null_on_oob=True).over("qid")
    return feat.with_columns(
        rank.cast(pl.Float32).alias(f"{score}_qrank"),
        (s - s.max().over("qid")).alias(f"{score}_qgap_best"),
        # gap to the best *other* candidate of this record (positive = clear winner)
        (s - pl.when(rank == 1).then(second).otherwise(s.max().over("qid")))
        .fill_null(1.0).alias(f"{score}_qmargin"),
        pl.len().over("qid").cast(pl.Float32).alias("q_ncand"),
    )


def add_s1_competition(feat: pl.DataFrame, s1agg: pl.DataFrame, score: str) -> pl.DataFrame:
    """Compare each pair with the other candidate records of the same S1 entity, using a
    small pre-aggregated per-S1 table (max score, count, count of strong candidates)."""
    return feat.join(s1agg, on="s1", how="left").with_columns(
        (pl.col(score) - pl.col("_s_max")).alias(f"{score}_sgap_best"),
        pl.col("_s_n").cast(pl.Float32).alias("s_ncand"),
        pl.col("_s_strong").cast(pl.Float32).alias("s_nstrong"),
    ).drop("_s_max", "_s_n", "_s_strong")


def hand_score(feat: pl.DataFrame) -> pl.DataFrame:
    """A cheap hand-made match score used to build competition features before any model."""
    return feat.with_columns(
        (pl.col("n_tset") + pl.col("n_ns_ratio") + pl.col("a_tset").fill_nan(0.5).fill_null(0.5)
         + pl.col("num_jac").fill_nan(0.5).fill_null(0.5)).alias("hand"))


def run(split: str, keep: int = KEEP_FEAT, nshards: int = NSHARDS):
    """Featurize in shards (all candidates of a query stay in one shard), then add the
    S1-side competition features in a second pass. Output: work/{split}_feat/part_*.parquet"""
    t = time.time()
    out_dir = WORK / f"{split}_{FEAT_DIR}"
    out_dir.mkdir(exist_ok=True)
    if any(out_dir.glob("*.parquet")):   # never overwrite previous experiments' data
        raise SystemExit(f"{out_dir} already has shards - choose a new ER_FEAT name")
    s1 = pl.read_parquet(WORK / f"{split}_s1{SRC_TAG}.parquet", columns=REC_COLS)
    q = pl.concat([pl.read_parquet(WORK / f"{split}_s{i}{SRC_TAG}.parquet", columns=REC_COLS) for i in (2, 3)])
    cand_lazy = pl.scan_parquet(WORK / f"{split}_{CAND_NAME}.parquet")
    keep_expr = pl.col("pre_rank") <= keep
    if "extra" in cand_lazy.collect_schema().names():     # v3: always keep extra-channel pairs
        keep_expr = keep_expr | (pl.col("extra") == 1)
    cand_lazy = cand_lazy.filter(keep_expr)
    aggs = []
    for i in range(nshards):
        cand = cand_lazy.filter(pl.col("qid").hash(seed=0) % nshards == i).collect()
        parts = [featurize(cand.slice(s, CHUNK), q, s1) for s in range(0, cand.height, CHUNK)]
        feat = add_query_competition(hand_score(pl.concat(parts)), "hand")
        del parts, cand
        aggs.append(feat.group_by("s1").agg(
            pl.col("hand").max().alias("_s_max"), pl.len().alias("_s_n"),
            (pl.col("hand") >= STRONG).sum().alias("_s_strong")))
        feat.write_parquet(out_dir / f"part_{i:02d}.parquet")
        print(f"  shard {i + 1}/{nshards}: {feat.height:,} pairs ({time.time() - t:.0f}s)", flush=True)
        del feat
    del q, s1
    s1agg = pl.concat(aggs).group_by("s1").agg(
        pl.col("_s_max").max(), pl.col("_s_n").sum(), pl.col("_s_strong").sum())
    n = 0
    for f in sorted(out_dir.glob("part_*.parquet")):
        feat = add_s1_competition(pl.read_parquet(f), s1agg, "hand")
        n += feat.height
        feat.write_parquet(f)
    print(f"{split}: {n:,} pairs, {feat.width} cols in {time.time() - t:.0f}s")


if __name__ == "__main__":
    for split in sys.argv[1:] or ["train"]:
        run(split)
