# Business Entity Resolution at Scale — Amazon ML Challenge 2026

My solution to the **Amazon ML Challenge 2026** (72-hour hackathon, 25–27 Sep 2026): match
~10 million noisy business records from two secondary sources to ~1.7 million reference
businesses, across the US, India and France.

| Metric | Score |
|---|---|
| Public leaderboard (macro F0.5) | **0.9763** |
| Internal test-like validation (macro F0.5) | **0.9831** (precision 0.998, recall 0.955) |
| Candidates scored per reference entity | **9.2 on average, max 15** (down from 31.4, max 60k+) |

## The problem

Each reference business (Source 1) has a clean name and address. Sources 2 and 3 contain the same
businesses written differently, plus many records that match nothing:

- transliterated / Devanagari names, injected accents, OCR digit swaps (`8ROTHERS`, `5ociety`)
- dropped or extra legal suffixes (`Pvt Ltd`, `LLC`, `SARL`), alternate names (`X aka Y`, `dba`)
- reordered and abbreviated addresses, state codes vs names, house-number noise, empty addresses
- **planted near-duplicate decoys**: a different business with one small change (house number, legal form, one name word)

For every reference entity the model must list all its matching records. Scoring is macro F0.5
per entity (precision counts twice as much as recall), so a wrong merge is worse than a miss.
Rules: only the provided data (no external lookups or gazetteers), and only MIT / Apache-2.0
models up to 8B parameters.

## Approach

```mermaid
flowchart LR
    A[Raw records<br/>US / India / France] --> B[Normalisation<br/>transliteration, abbreviations,<br/>legal forms, numbers]
    B --> C[Blocking stage 1<br/>per-country TF-IDF top-k<br/>+ char-3gram channel for hard records]
    C --> D[Blocking stage 2<br/>rule-based re-rank<br/>top-2 per record, cap 15 per entity]
    D --> E[Cross-encoder<br/>fine-tuned multilingual-e5-small]
    E --> F[LightGBM<br/>~90 features, trained with<br/>entity dropout]
    F --> G[Decision rule<br/>record → best entity if p ≥ 0.75]
```

1. **Normalisation** (`normalize.py`): `anyascii` transliteration, an Indic-script word dictionary
   *learned from the training matches* (536 mappings, e.g. `sophtveyr → software`), abbreviation and
   state-code maps for the US, India and France, legal-suffix extraction, alternate-name splitting,
   and house-number / postcode parsing.
2. **Blocking, stage 1** (`blocking.py`, `blocking_extra.py`): sparse TF-IDF retrieval per country
   (name ⊕ address vector, plus address-only), and a character-3-gram name channel only for hard
   records (empty address, domain-style names, script names). Recall ceiling: 97.4%.
3. **Blocking, stage 2** (`reduce.py`): a cheap hand-crafted fuzzy score re-ranks candidates. I keep
   the top 2 per record and at most 15 per reference entity, which makes the candidate set 3.4×
   smaller for less than 0.1 point of F0.5 (0.9838 → 0.9831 on test-like validation).
4. **Cross-encoder** (`colab/`): `intfloat/multilingual-e5-small` (MIT, 118M params), fine-tuned on
   the training pairs on a Colab L4 GPU (holdout AUC 0.9998). It scores every final candidate pair.
5. **LightGBM** (`train_ce.py`): ~90 pair features (fuzzy name/address similarity, house-number
   detail, legal-form conflicts, competition features such as rank and margin among a record's
   candidates) plus the cross-encoder score.
6. **Decision**: since each record belongs to at most one entity, each record is assigned to its
   best-scoring entity if the probability is ≥ 0.75, otherwise left unmatched.

## What made the difference

- **Finding the train→test shift.** My first model scored 0.966 on validation but only 0.952 on the
  leaderboard. Test had ~5.8 secondary records per entity vs 4.7 in train with the same number of
  true matches, which suggested ~20% of reference entities had been removed from test, leaving
  "orphan" records that look like real matches. I built a **test-like validation** that simulates
  this (drop 20% of entities and recompute all features). From then on it tracked the
  leaderboard with a stable offset, so I could compare ideas without spending submissions.
- **Orphan-aware training.** I trained with the same entity dropout so the model learns to reject
  orphans. Together with the detail features and French fixes below, this gave **+1.6 points** on
  the leaderboard (0.952 → 0.968); on test-like validation the same model went 0.963 → 0.978.
- **France-specific fixes.** France appeared only in test. Error analysis found `N°12` being
  transliterated to `Ndeg12` (destroying the house number in 5% of French records), regions vs
  départements, and dotted legal forms (`S.A.R.L`) split into letters.
- **House-number detail features** to separate true variants (zero-padding `0200`/`200`, letter
  suffixes, dropped digits) from decoys (same-length digit changes such as `212`/`205`).
  These halved the pairwise error.
- **The cross-encoder** added another +0.8 on the leaderboard, including on France.

## Experiment log

| Version | Change | Validation | Public LB |
|---|---|---|---|
| v1 | TF-IDF blocking + fuzzy features + LightGBM | 0.966 | 0.952 |
| v2 | 2-stage stacking | 0.970 | 0.948 (overfit to the train distribution) |
| v5 | entity-dropout training + detail features + French fixes | 0.978 (test-like) | 0.968 |
| v6 | + fine-tuned cross-encoder | 0.984 (test-like) | 0.976 |
| **v8b** | **+ stage-2 blocking (3.4× fewer candidates), final** | **0.983 (test-like)** | **0.9763** |

## Repository

```
code/business_entity_resolution/
├── src/            pipeline (normalisation → blocking → features → model → prediction) + analysis
├── colab/          cross-encoder fine-tuning and scoring notebooks
├── README.md       exact commands to reproduce the final submission
└── requirements.txt
```

The competition dataset is **not included** (it belongs to the organisers). To reproduce, place the
official `student_resource/` folder at the repository root and follow
[`code/business_entity_resolution/README.md`](code/business_entity_resolution/README.md).

**Stack:** Python 3.11, Polars, scikit-learn, sparse_dot_topn, RapidFuzz, anyascii, LightGBM,
PyTorch + Hugging Face Transformers. Built on a 16 GB laptop plus a Colab L4 GPU.
