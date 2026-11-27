# URLPhishingDrift

**Robustness Forgetting in Continually Updated Phishing URL Detectors**

Code, benchmark construction and experiment scripts for the paper

> X. H. Vu, T. H. Vo, T. H. Vu, "Robustness Forgetting in Continually Updated Phishing URL Detectors:
> A Longitudinal Benchmark under Temporal Drift and Problem-Space Attacks," submitted to *IEEE Access*, 2026.

The repository rebuilds the longitudinal benchmark (JPCERT/CC phishing URLs and matched benign URLs,
2020Q1–2026Q3), generates the fixed problem-space adversarial sets, runs every update policy, and
regenerates all tables and figures of the paper.

## Contents

| Path | Purpose |
|---|---|
| `config.py`, `common.py` | Benchmark parameters (period, locked quarters, split ratios, caps) |
| `s02_collect_jpcert.py` | Download the JPCERT/CC phishing URL list |
| `s03_collect_tranco.py`, `s04c_collect_tranco_roots.py` | Stable Tranco top-1M domains and their homepages (benign) |
| `s04b_collect_cc_parquet.py` | Benign page URLs of the same domains from the Common Crawl columnar index |
| `s05_normalize_split.py` | Normalisation, eTLD+1 (PSL with private section), shortcut controls, salted-hash domain-disjoint splits |
| `s06_audit_leakage.py` | Nine leakage checks (must all PASS) |
| `experiments/` | Detectors, attacks, update policies, metrics, analyses, figures |
| `test_offline.py`, `experiments/test_*.py` | Offline end-to-end tests on synthetic data (CPU) |

`s01_collect_phishstats.py` and `s04_collect_commoncrawl.py` are earlier collectors kept for completeness;
the paper uses JPCERT/CC (s02) and the Parquet-based Common Crawl collector (s04b).

## Installation

Python ≥ 3.10.

```bash
pip install -r requirements.txt
# PyTorch: install the build matching your CUDA version, e.g.
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Experiments were run on a single NVIDIA GeForce RTX 5070 Ti (16 GB), PyTorch 2.11, CUDA 12.8. XGBoost and Formal-7 run on CPU.
Run the offline tests first; each prints a final `... DEU DAT` (all passed) line:

```bash
python test_offline.py
python experiments/test_experiments.py
python experiments/test_e3.py
python experiments/test_e6.py
python experiments/test_e7.py
```

## Reproducing the paper

Run all commands from the repository root. Every collector and training script is resumable.

### 1. Build the benchmark (Section III)

```bash
python s02_collect_jpcert.py
python s03_collect_tranco.py
python s04c_collect_tranco_roots.py
python s04b_collect_cc_parquet.py
python s05_normalize_split.py          # -> data/processed/jpcert.csv.gz
python s06_audit_leakage.py            # -> data/processed/audit_jpcert.txt (all PASS)
```

### 2. Experiments

| Paper | Command | Output |
|---|---|---|
| Table (E1), Fig. 1–2: random vs. domain-disjoint vs. temporal; decay of frozen models | `python experiments/run_e1_e2.py` then `python experiments/analyze_e1_e2.py`, `python experiments/diagnose_e2.py` | `results/e1_e2/` |
| W0 sensitivity | `python experiments/compare_w0.py --a results/e1_e2 --b results/e1_e2_w0full` | `results/e1_e2_w0full/` |
| Alg. 1: fixed transfer-adversarial sets | `python experiments/e3_gen_adv.py` | `data/processed/adv_jpcert.csv.gz` |
| Table (E3), Fig. 3–4: update policies, robustness forgetting | `python experiments/run_e3.py --models xgb cnn bert --seeds 0 1 2 3 4` then `python experiments/analyze_e3.py --metric auc` and `--metric tpr1` | `results/e3/` |
| Fig. 5: leave-one-family-out | `run_e3.py --policies U8-F1 ... U8-F6 RACL-F1 ...` then `python experiments/analyze_e5_lofo.py` | `results/e3/e5_lofo_*.md` |
| Alg. 2, RACL-URL and ablation | `run_e3.py --policies RACL RACLnA RACLnB RACLnC` | `results/e3/` |
| Locked quarters (table, Fig. 6) | `python experiments/e3_locked_eval.py` | `results/e3/locked_eval.md` |
| Robustness checks: stronger attack, OpenPhish source (Section V-G) | `powershell -File experiments/run_e6.ps1` (or the commands inside it) | `results/e6/` |
| Adaptive (target-aware) attack | `python experiments/e7_adaptive.py` | `results/e7/adaptive_eval.md` |
| All figures and LaTeX tables | `python experiments/make_figures.py` | `results/figures/` |

`experiments/run_seeds34.ps1` lists the exact policy set used for seeds 3 and 4.
The locked quarters 2026Q2–Q3 are only scored by `e3_locked_eval.py`, `e6_eval_final.py` and
`e7_adaptive.py`, after all modelling decisions.

### Main settings

All hyper-parameters are in `config.py` and `experiments/exp_config.py`: W0 = 2020Q1–Q2, 23 quarterly
updates, 500 attack seeds per quarter, k = 8 candidates per seed and plan (k = 32 for the strong set),
replay buffer 5,000 URLs, RACL-URL buffers 2,500 + 2,500, distillation weight 1, five seeds (0–4).

## Data availability

* **Phishing URLs:** JPCERT/CC phishurl-list (<https://github.com/JPCERTCC/phishurl-list>); OpenPhish
  community feed history (<https://github.com/openphish/public_feed>). Please follow the terms of the
  original sources.
* **Benign URLs:** Tranco list (<https://tranco-list.eu>) and Common Crawl (<https://commoncrawl.org>).
* **Released with this repository** (`release/`):
  * `benchmark.csv.gz` - all 395,210 normalised URLs with registrable domain (`etld1`), quarter, label
    (1 = phishing), split (`train`, `val`, `heldout`, `locked_heldout`, `locked_seen`) and the
    near-duplicate flag used for the strict subsets;
  * `ext_openphish.csv.gz` - the external OpenPhish evaluation set (32,000 URLs, 2024Q4-2026Q3);
  * `adv_*.csv.gz` - the fixed transfer-adversarial sets (main, strong, locked, OpenPhish);
  * `audit_jpcert.txt` and `SHA256SUMS` (check with `sha256sum -c SHA256SUMS`).
* **Results:** `results/` holds the summary tables, per-seed matrices and figures behind every table and
  figure of the paper (model checkpoints are not included).

## Audit

`release/audit_jpcert.txt` contains the nine leakage checks of the benchmark (all PASS), including zero
shared registrable domains and hosts between training/validation data and any evaluation set across all
27 quarters.

## Citation

See `CITATION.cff`. The citation will be updated after publication.

## License

Code: MIT (see `LICENSE`). Data derived from third-party sources remains under the terms of those sources.
