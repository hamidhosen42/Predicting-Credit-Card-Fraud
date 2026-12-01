# Predicting Credit Card Fraud — Kaggle Playground S6E11

![cover](docs/images/cover.png)

Research code for [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11): binary fraud prediction scored by ROC AUC.

**Result: 255th / 3,768 on the private leaderboard (top 7%).**
Solution writeup: [255th Private: Honest Nested LR Stack + Zero-Fraud Zones](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/255th-private-honest-nested-lr-stack-zero-fraud)

| Final | What it is | Public | Private |
|---|---|---|---|
| **F17Z_F14N_zonesV2** | Honest nested LR stack + zero-fraud zones | 0.95311 | **0.94939** (counted) |
| H4_AG2_kalupper50 | Public-board blend (extrapolated public files) | 0.95805 | 0.94543 |

The two finals were picked as a "barbell": one CV-anchored file and one public-board file. Kaggle scores the better of the two. The honest stack carried the result; the public-best file lost about 0.004 AUC on the private 80%.

## Approach

**Validation**
- One frozen split for everything: `StratifiedKFold(5, shuffle=True, random_state=42)`.
- Every member is turned into a per-fold logit-rank, `logit((rank - 0.5) / n)`.
- Every stack and every candidate member is evaluated nested on the same folds.
- Keep rule:
  - at least +1e-5 AUC
  - at least 4 of 5 folds up
  - the gain must survive when near-duplicate members are averaged into correlation clusters

**Member bank (about 294 OOF/test pairs)**
- Public notebooks: GBDTs, EBMs, GLMs, RealMLP, TabM, TabPFN, GPT-2 style LMs and earlier stacks.
- Our own members:
  - a target-first distilgpt2 language model (OOF AUC 0.9488)
  - a kNN-to-original-data label member
- Every member is checked so that its OOF and its test file come from the same model.

**Final model (F17Z)**
1. Logistic regression stack (C=0.005) over the whole bank.
2. Rank-averaged with two public wide stacks.
3. Rule-based zero-fraud zones pushed to the bottom. These are `merchant_risk_score` / `velocity_score` / clean-flag regions with 0 training frauds in every fold.
4. Nested OOF AUC 0.952695.

![public vs private](docs/images/g1_public_vs_private.png)

## What did not transfer

| Idea | Result |
|---|---|
| Pairwise hard-negative ranking stack | +33e-5 OOF, but −59e-5 public. It learned seed noise between near-duplicate members. |
| Data-mined zero-fraud boxes | −22e-5 nested; they put frauds into the held-out fold. |
| Extra members (2nd LM seed, TabICL, density GRU, copula/GMM, pair likelihood) | All between −0.35e-5 and +0.26e-5 in the stack. |
| Public-board extrapolation | +490e-5 public, about −400e-5 private. |

![experiments](docs/images/g3_experiments.png)
![public to private](docs/images/g2_slope.png)

## Repository layout

| Path | Contents |
|---|---|
| `experiments/stack2.py` | Nested LR stacker over the member bank (per-fold logit-ranks) |
| `experiments/rx.py` | Research harness: F14N baseline and `add()` to test a new member inside the stack |
| `experiments/banks2.py`, `transfer_diag.py` | Bank loading, dedupe, OOF-vs-test consistency checks |
| `experiments/zones_f13.py`, `e36_zones_v2.py`, `e37_nested_zones.py` | Zero-fraud zones: v1, v2, and a nested audit of mined zones |
| `experiments/restack_nov23.py` | Builds the F14N stack |
| `experiments/lm_tf.py`, `kaggle_lm/` | Target-first LM member (Apple MPS / Kaggle GPU) |
| `experiments/knn_orig.py` | kNN-to-original-data member |
| `experiments/e*.py` | Individual experiments (E01–E37) |
| `experiments/lab_*.py` | Public-board blends (public LB only, not used as honest finals) |
| `experiments/experiments.csv` | Experiment registry: hypothesis, fold results, decision |
| `notebooks/` | Kaggle / Colab notebooks (E1, X3, density GRU) |
| `research/` | Final recommendation, diagnostics and logs |
| `tools/submit.py`, `tools/kg.sh` | Submission and Kaggle CLI helpers |

## Reproducing

This repository holds code only. The following are not included:
- competition data
- downloaded public OOF banks
- OOF/test arrays
- submission files

To reproduce:
1. Download the competition data into `data/` (`train.csv`, `test.csv`, `sample_submission.csv`).
2. Place the public OOF banks under `banks/` and `banks_new/`.
3. Run `experiments/banks2.py` to index the banks, then `experiments/restack_nov23.py` and `experiments/e36_zones_v2.py`.
4. `tools/kg.sh` reads a Kaggle API token from a local `token.txt`, which is git-ignored. Never commit it.

## Lessons

- With a 20% public split, trust nested CV over the public leaderboard.
- Keep at least one CV-anchored final. Make sure the two finals are genuinely different: our two honest candidates had test Spearman 0.997, which is almost no hedge.
- Before stacking, check that each member's OOF and test predictions come from the same model.
- Our best private submission was an early simple LR stack (0.94957). Most later OOF gains were within noise on private.

## Acknowledgements

Thanks to everyone who shared OOF banks and ideas on Kaggle, including goodpjw2008, megayak, kout, alexchilton, amanatar, sadamtorres, malyshevdanil, mathsonchain and dhananjayk2609.
