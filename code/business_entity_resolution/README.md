# Business Entity Resolution — Amazon ML Challenge 2026

Two-stage blocking + fine-tuned cross-encoder + LightGBM, trained with S1-entity dropout.
Uses only the provided data (no external lookups). All libraries and models are MIT /
Apache-2.0 / BSD / ISC: LightGBM (MIT) and `intfloat/multilingual-e5-small` (MIT, 118M params,
fine-tuned only on the provided training pairs, run offline).

## Setup

```bash
python -m pip install -r requirements.txt          # Python 3.11; CPU machine with >= 16 GB RAM
```

Place the official `student_resource/` folder at the repository root (next to `code/`), so the data
is at `student_resource/dataset/{train,test}/`. Intermediate files go to `work/` (~30 GB).
The cross-encoder steps need a GPU; I used Google Colab (L4) with the notebooks in `colab/`.

Pipeline versions are selected with environment variables (`src/config.py`):
`ER_SRC` (normalised record cache), `ER_MAIN_CAND` / `ER_CAND` (candidate files), `ER_FEAT`
(feature folder), `ER_RUN` (model/output folder), `ER_FR_NAMES=1` (French name rules).
No step overwrites an existing output folder.

## Reproduce the final submission (run from the repository root)

```bash
S=code/business_entity_resolution/src

# 1. Normalise all sources (train: default caches; test: French name rules on, cache tag _v7)
python $S/prepare.py train
ER_SRC=_v7 ER_FR_NAMES=1 python $S/prepare.py test
python $S/translit_dict.py                                  # learn Indic-script dictionary (train) + apply to train
ER_SRC=_v7 python $S/translit_dict.py apply test            # apply the same dictionary to test

# 2. Blocking stage 1: TF-IDF retrieval + character channel for hard records
python $S/blocking.py train
ER_CAND=cand_v3 python $S/blocking_extra.py train
ER_SRC=_v7 ER_MAIN_CAND=cand_v7main python $S/blocking.py test
ER_SRC=_v7 ER_MAIN_CAND=cand_v7main ER_CAND=cand_v7 python $S/blocking_extra.py test

# 3. Pairwise features on the stage-1 candidates
ER_CAND=cand_v3 ER_FEAT=feat_v3 python $S/features.py train
ER_SRC=_v7 ER_CAND=cand_v7 ER_FEAT=feat_v7 python $S/features.py test

# 4. Blocking stage 2: fuzzy re-rank, top-2 per record, at most 15 per S1  -> final candidate set
ER_FEAT=feat_v3 python $S/reduce.py build train feat_v8 2 15
ER_FEAT=feat_v7 ER_SRC=_v7 python $S/reduce.py build test feat_v8 2 15

# 5. Cross-encoder (GPU): fine-tune + score (colab/ce_matcher.ipynb, pairs from export_ce.py),
#    then score the remaining final candidates (export_ce_v8.py -> colab/ce_score_v8.ipynb).
#    Download the score parts into work/ce_scores/ and work/ce_scores_v8/.

# 6. Final LightGBM (S1-dropout training, test-like validation) and prediction
#    (final model = "v8b": trained on all eligible training records; ER_REF_RUN only adds a
#     comparison with an earlier run and can be dropped if work/v6 does not exist)
ER_FEAT=feat_v8 ER_RUN=v8b ER_TRAIN_FRAC=100 ER_REF_RUN=v6 python $S/train_ce.py train
ER_FEAT=feat_v8 ER_SRC=_v7 ER_RUN=v8b python $S/train_ce.py predict 0.75
#    -> work/v8b/output_feat_v8_thr0.75/{matching_results.tsv, candidate_pairs.tsv}

# 7. Validate
python student_resource/utils/validate_submission.py --matching work/v8b/output_feat_v8_thr0.75/matching_results.tsv \
       --candidate work/v8b/output_feat_v8_thr0.75/candidate_pairs.tsv --test-dir student_resource/dataset/test --check-ids
```

Note on step 1: my training caches were built before the French/degree-sign rule (`N°` → `no`)
was added to `normalize.py`. It changes fewer than 0.03% of training records, so regenerating the
caches with the current code gives a negligibly different training set.

Note on step 5: the cross-encoder's fine-tuning pairs (`export_ce.py`) are the top-ranked
candidates of a first-generation LightGBM (`stage2.py oof` / `test_p1`). That only decides which
training pairs the CE learns from. At inference the CE scores **every** pair of the final
candidate set, so the test-time cascade is exactly: candidate set → CE → LightGBM.

Approximate run times on a 12-thread laptop: blocking ~2 h (train) + ~45 min (test), features
~15 min per split, stage 2 ~2 min per split, LightGBM training + validation ~25 min, prediction
~15 min; cross-encoder ~30 min fine-tuning + ~1.5 h scoring on an L4 GPU.

## Source files (`src/`)

| file | purpose |
|---|---|
| `config.py` | paths, version environment variables |
| `normalize.py` | name/address normalisation (transliteration, abbreviations, legal suffixes, alt names, numbers, French rules) |
| `prepare.py` | applies normalisation to all six source files |
| `translit_dict.py` | learns (from training matches) and applies the Indic-script word dictionary |
| `blocking.py` | blocking stage 1: per-country TF-IDF top-k (combined name+address, address-only) |
| `blocking_extra.py` | blocking stage 1: character-3-gram name channel for hard records |
| `features.py` | pairwise fuzzy, house-number, legal-form and candidate-list features |
| `reduce.py` | blocking stage 2: rule-based re-rank, top-K per record, cap per S1 |
| `export_ce.py`, `export_ce_v8.py` | export text pairs for the cross-encoder |
| `train_ce.py` | final model: LightGBM with CE features, S1-dropout training, test-like validation, prediction |
| `train_dropout.py`, `s1_dropout.py` | S1-dropout training without CE; orphan simulation |
| `metric.py` | macro F0.5 (as in the problem statement) + validation split |
| `stage2.py`, `train.py`, `predict.py`, `rethreshold.py` | earlier model generations (v1/v2) kept for reference |
| `eda.py`, `eval_blocking.py`, `err_analysis.py`, `snapshot.py` | analysis and experiment tracking |

`colab/`: `ce_matcher.ipynb` (fine-tune + score), `ce_score_v8.ipynb` (score only), and the
generators `make_notebook*.py`.

## Validation protocol

S1 entities with `zlib.crc32(entity_id) % 5 == 0` (~20%) are held out. The **test-like**
validation additionally drops a random 20% of all S1 entities (seed `"drop:"`), which turns their
records into orphans as in the test set. Candidate-list features are then recomputed, and macro
F0.5 is computed on the remaining validation entities. Training uses a different random 20% drop
(seed `"tdrop:"`).
