# Public Notebooks — playground-series-s6e11 (Predicting Credit Card Fraud)

*Snapshot 2026-11-12. Read-only research: source, metadata and execution logs were pulled with `kaggle kernels pull -m` and `kaggle kernels logs` for 68 notebooks. The raw files are in `research/notebooks/src/<owner__slug>/`. Each folder holds `_dump.txt` (code and markdown), `_log.txt` (stdout of the latest run) and `_files.txt` (output listing).*

**Evidence labels used throughout**
- **VERIFIED (log)**: the number is printed in the stdout of the notebook's latest Kaggle run (`kaggle kernels logs`), computed from OOF arrays in that run.
- **PARTICIPANT CLAIM**: the number appears in a title, in markdown or in a hard-coded print. Every public-LB number is a claim, because the Kaggle API exposes no per-kernel LB score. Where several authors attach the same SHA-256-checked file and all quote the same LB, I note that the claims are consistent with each other. That is still not verification.
- **HYPOTHESIS**: my interpretation.

**Basics**
- **Notebook count:** 325 unique public notebooks. Every sort order (voteCount, dateRun, dateCreated, scoreDescending, hotness) paged out to the same 325. The listing is in `kernels_list_raw.csv`.
- **Metric:** ROC-AUC. Every notebook scores with `roc_auc_score`, ladder authors write that "AUC only sees order", and submissions are rank-transformed without complaint. I did not read the competition page itself.
- **Public LB share:** about 20% of the 299,984 test rows (≈60k), as stated by several authors.
- **Original dataset:** `uditjain13/credit-card-fraud-detection-2026` (20,000 rows, 1.695% fraud against 1.670% in train). The fraud rates are VERIFIED in the goodpjw2008 Part 12 log.

---

## 1. Ranked table

### A. Verified high-scoring (nested or OOF CV ≥ 0.9523 printed in the run log; public LB still a claim)

| Rank | Notebook | Author | Public LB (claim) | CV (source) | Model | Key Technique | Overfit Risk | Reproducible? | Link |
|---|---|---|---|---|---|---|---|---|---|
| 1 | S6E11 Fraud \| Part 4: Final Blend, LB 0.952 | dhananjayk2609 | 0.952 (title) / 0.95294 (md) | 0.95259 nested (log) | meta-stack of public OOF banks + goodpjw wide LM stack | wide pooled LR stack + mix | med | PARTIAL (30+ inputs) | [link](https://www.kaggle.com/code/dhananjayk2609/s6e11-fraud-part-4-final-blend-lb-0-952) |
| 2 | S6E11 \| Beginner → Expert \| LB 0.95306 | yashteotia | 0.95306 | 0.95262 (log, mean of own 278-model stack and goodpjw's) | own digit-TE trees/GLM-boost + pooled stack | wide pooled stack, averaged with an independent wide stack | low-med | PARTIAL | [link](https://www.kaggle.com/code/yashteotia/s6e11-beginner-expert-lb-0-95306) |
| 3 | Credit Card Fraud \| LB 0.9530 \| Shallow-Tree Stack | alexchilton | 0.9530 | 0.95257 (log, held-out over 3 extra splits, 167-member stacker) | shallow trees, GLMs + public bank | wide stack; **ladder replay experiment** | med | PARTIAL | [link](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9530-shallow-tree-stack) |
| 4 | S6E11 Part 12 \| Wide Stack + 2nd LM \| LB 0.95298 | goodpjw2008 | 0.95298 | **0.952565** nested (log) | 4-/3-leaf LGBM, d2 XGB, GLMs, RealMLP, EBM, GLM-boost, GPT-2, megayak LM (201 members) | per-value + digit TE; converged LR stack; nested CV | low-med | PARTIAL (~5 h CPU with artifacts) | [link](https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298) |
| 5 | S6E11 Fraud: Wide Pooled Stack, Every Bank Found | sameershaikh27 | 0.95277 (md) | 0.95253 nested (log) | 219 public OOF members | gate + C-averaged LR stack | med | PARTIAL | [link](https://www.kaggle.com/code/sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found) |
| 6 | S6E11 \| 145 OOF Pairs, One Stack \| LB 0.95246 | dariushafshar | 0.95246 | 0.952312 (log) | 145 OOF pairs | fixed-C LR stack, preregistered | low | Y (~83 min CPU) | [link](https://www.kaggle.com/code/dariushafshar/s6e11-145-oof-pairs-one-stack-lb-0-95246) |

### B. Claimed, unverified (no OOF behind the submitted file; ladders and blends of public outputs)

| Rank | Notebook | Author | Public LB (claim) | CV | Model | Key Technique | Overfit Risk | Reproducible? | Link |
|---|---|---|---|---|---|---|---|---|---|
| 7 | S6E11 LM Ladder \| Two GPT-2 Seeds \| LB 0.95354 *(user-submitted)* | goodpjw2008 | **0.95354** (current top public notebook) | none for the file; the seed-swap move is +1.9e-5 on nested OOF (md) | none trained in kernel (own LM7 and GPT-2 seed-2026 trained elsewhere) | LM ladder: S10 + 0.6(S10−S9) + LM steps + GPT-2 seed swap | **very high** | Y (hash-checked inputs) | [link](https://www.kaggle.com/code/goodpjw2008/s6e11-lm-ladder-two-gpt-2-seeds-lb-0-95354) |
| 8 | S6E11 \| On the journey to your first top 100 | daoviet | 0.95351 | "Local CV 0.95378" is hard-coded and impossible for a test-only extrapolation | GP (gplearn) + DVAE claimed; outputs a precomputed file | V17 + 0.05(GPD−F) | very high | N | [link](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100) |
| 9 | S6E11 \| Three Ladders, One Trim \| LB 0.95348 *(user's "Three Ladders, Two Steps" is most likely an earlier version title)* | areebbb | 0.95348 | none; author reports the LB-winning moves **lose** on CV | none | ladder plus an LM trim from 0.12 to 0.09 | very high | Y | [link](https://www.kaggle.com/code/areebbb/s6e11-three-ladders-one-trim-lb-0-95348) |
| 10–13 | Two Ladders One Step Further / Independent Wide-Stack Blend / Compact LM Ladder (×2) | samanyu1808 | 0.95343 (12% version) | single-leg OOF only (log: MegaLM 0.950428; MegaLM+GLM-boost 0.951853) | none | S10 + 0.15(LM−S9) and variants | very high | Y | [link](https://www.kaggle.com/code/samanyu1808/s6e11-two-ladders-one-step-further) |
| 14 | Fraud Signal Lab \| GPT-2 and GLM Fusion *(user-submitted)* | malyshevdanil | 0.95341 (v7) | none | none | Apex + 0.2(Apex − Strike9) in probit-rank space; earlier versions held the "FSL 65/35" recipe | very high | Y | [link](https://www.kaggle.com/code/malyshevdanil/fraud-signal-lab-gpt-2-and-glm-fusion) |
| 15 | S6E11 \| Podium Apex \| Public LB 0.95340 ("Strike 10") | amanatar | 0.95340 | none | none (re-emits a frozen file; log `status: MATCH`) | LB-gradient extrapolation from Strike 9 | very high | PARTIAL | [link](https://www.kaggle.com/code/amanatar/s6e11-podium-apex-public-lb-0-95340) |
| 16 | Rank Blend of Top Public \| LB 0.95333 | jamaluddin99 | 0.95333 | none (wide stack OOF 0.95252 in log) | none | 0.6/0.4 rank mean of two ladder files | high | PARTIAL | [link](https://www.kaggle.com/code/jamaluddin99/s6e11-rank-blend-of-top-public-lb-0-95333) |
| 17 | S6E11 \| Grandmaster Ladder \| LB 0.95330 ("Strike 9") | moranzavdi | 0.95330 | none | GPT-2 medium 5-fold, SoftPseudo etc., all claimed and trained locally | "LB-gradient ascent" over ~10 strikes | very high | **N** | [link](https://www.kaggle.com/code/moranzavdi/s6e11-grandmaster-ladder-lb-0-95330) |
| 18 | [0.95301] Rank-Logit Ensembling Guide | tuboa2 | 0.95301 | none (log shows a hash-check failure) | none | FSL 65/35 recipe | high | N/PARTIAL | [link](https://www.kaggle.com/code/tuboa2/0-95301-rank-logit-ensembling-guide) |
| 19 | The Golden Signal \| Consensus Blend V22 | lucifer19 | 0.95300 | LM stack alone 0.95256513 (log); full blend has no OOF | none | 0.65 wide LM stack + 0.35 Part 9 (FSL 65/35) | high | Y | [link](https://www.kaggle.com/code/lucifer19/the-golden-signal-consensus-blend-v22) |
| 20 | S6E11 Sovereign Fusion Solution | amanatar | 0.95280 (md) | claim 0.952501, UNVERIFIED | none (re-emits a precomputed file) | "adaptive tail sieve" | high | N | [link](https://www.kaggle.com/code/amanatar/s6e11-sovereign-fusion-solution) |
| 21 | Public Submission Fusion (No OOF) | sameershaikh27 | 0.95223 (md) | none | none | weights read off a public-LB curve | high | PARTIAL | [link](https://www.kaggle.com/code/sameershaikh27/s6e11-fraud-public-submission-fusion-no-oof) |
| 22 | EDA \| blend \| LB-0.95239 *(user-submitted)* | saamhm | 0.95239 (title) | the latest run was a DEBUG run on 30k rows (log 0.93297); full-run markdown claims 0.94770 | XGB + CatBoost (Optuna) | 80% public ladder files + 20% own model; feeds its own earlier output back in | high | N (debug run) | [link](https://www.kaggle.com/code/saamhm/eda-blend-lb-0-95239-credit-card-fraud) |
| 23 | Predicting Credit Card Fraud \| Getting Started *(user-submitted)* | malyshevdanil | 0.95239 | none | none | 0.6 Sovereign Fusion + 0.4 goodpjw Part 9/10 (ranks) | high | PARTIAL | [link](https://www.kaggle.com/code/malyshevdanil/predicting-credit-card-fraud-getting-started) |
| 24 | Midnight Frauds \| 0.95239 | slimypunk03 | 0.95239 | none | none | 0.99 × an unattributed 0.95240 file | high | N | [link](https://www.kaggle.com/code/slimypunk03/midnight-frauds-0-95239) |
| 25–28 | PS-s6e11 EoS (4), (5) h-blend, (7) *(user-submitted)*, (8) h-blend hybrid | nina2025 | no title claim; inputs are named by LB (0.95093 … 0.95239) | none | none | **h_blend** per-row sorted-position weights | very high | PARTIAL | [EoS 7](https://www.kaggle.com/code/nina2025/ps-s6e11-eos-7) |

### C. Strong CV-training pipelines (end-to-end models; CV VERIFIED in log unless noted)

| Rank | Notebook | Author | Public LB (claim) | CV (log) | Model | Key Technique | Overfit Risk | Reproducible? | Link |
|---|---|---|---|---|---|---|---|---|---|
| 29 | Per-Value + Digit TE \| Shallow-Tree Stack | megayak | 0.95226 (v10) | 0.951864 nested with LM; 0.951442 without; glm_boost 0.951375 | GLM → GLM-offset LGBM/XGB (GLM-boost), target-first LM | **GLM-boost**, value counts, label-first T≈0.7 analysis | med | PARTIAL (LM trained on a laptop GPU) | [link](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack) |
| 30 | Digit Keys, Target Encoding, Open OOF | arizalfirdaus123 | – | 0.95109 (10-fold LR stacker) | shallow GBDT + GLM | digit keys, open OOF | low | Y | [link](https://www.kaggle.com/code/arizalfirdaus123/s6e11-digit-keys-target-encoding-open-oof) |
| 31 | GLM-Boost, Digit-Level Risk & Residual Learning | nirmalpatel02 | – | 0.951048 (bagged GLM-boost) | GLM-boost | close copy of megayak's GLM-boost recipe | low | Y | [link](https://www.kaggle.com/code/nirmalpatel02/glm-boost-digit-level-risk-residual-learning) |
| 32 | 100% Self-Trained Stack \| LB 0.95154 | sidhaarthshree | 0.95154 | 0.95084 | 4-leaf LGBM, d2 XGB, joint GLM, RealMLP | per-value + digit TE engine (forked by nilanjansaha123 and lazyyeou) | low | Y (~3.5 h) | [link](https://www.kaggle.com/code/sidhaarthshree/s6e11-100-self-trained-stack-lb-0-95154) |
| 33 | Digit Keys + Stack \| LB 0.95096 | aphoristicartist | 0.95096 | 0.95064 | LGBM with GPT-2 token keys + stack | digit keys | low | Y | [link](https://www.kaggle.com/code/aphoristicartist/s6e11-fraud-digit-keys-stack-lb-0-95096) |
| 34 | GLM-Offset Trees & Review Budgets | georgymamarin | GLM-boost blend 0.9514 (md) | raw LGBM 0.94509; H10 fold AUCs in log | GLM-offset trees | review-budget (precision@k) analysis | low | PARTIAL | [link](https://www.kaggle.com/code/georgymamarin/s6e11-fraud-glm-offset-trees-review-budgets) |
| 35 | LB 0.95121 \| RealMLP Stacking | ektarr | 0.95121 | 0.950610 (in-sample: stack coefficients are hard-coded) | RealMLP + LGBM | digit keys + RealMLP | med | Y (GPU) | [link](https://www.kaggle.com/code/ektarr/lb-0-95121-realmlp-stacking) |
| 36 | Single XGB + TE Features \| CV 0.9504 | masayakawamata | – | 0.9504 | XGB | fold-safe TE | low | Y | [link](https://www.kaggle.com/code/masayakawamata/s6e11-single-xgb-te-features-cv-0-9504) |
| 37 | Beginner EDA to a Blended Baseline | mehreenrahman | – | 0.95030 (Optuna LGBM) | LGBM/XGB/Cat | value/digit features | low-med | Y | [link](https://www.kaggle.com/code/mehreenrahman/s6e11-beginner-eda-to-a-blended-baseline) |
| 38 | **GPT-2 Target-First Classifier \| CV 0.9500** | masayakawamata | – | **0.9500272** (log manifest; folds 0.94888 / 0.95032 / 0.95531 / 0.94987 / 0.94585) | GPT-2 small generative classifier | **target-first LM** (Deotte S6E10 recipe) | low | PARTIAL (~120 GPU-h, code on GitHub) | [link](https://www.kaggle.com/code/masayakawamata/s6e11-gpt-2-target-first-classifier-cv-0-9500) |
| 39 | Reading the Generator Fingerprints | soichiroshido | – | 0.950049 | LGB/GLM/XGB | generator-artifact features | low | Y | [link](https://www.kaggle.com/code/soichiroshido/reading-the-generator-fingerprints-s6e11-fraud) |
| 40 | RealMLP · PyTorch | yekenot | – | 0.95002 | RealMLP | strong NN member, used in every pool | low | Y (GPU, ~9 min) | [link](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytorch) |
| 41 | EDA and Reproducible Tree Ensemble | wguesdon | – | 0.949251 | LGB/XGB/Cat + TE | early small-tree insight | low-med | Y | [link](https://www.kaggle.com/code/wguesdon/s6e11-eda-and-reproducible-tree-ensemble) |
| 42 | K9 GPT-2 Storyteller TPU | mojjeed | – | 0.94898 (fold 0 only) | GPT-2 on a TPU v5e-8 | independent re-implementation of the target-first LM | low | PARTIAL (TPU) | [link](https://www.kaggle.com/code/mojjeed/s6e11-k9-gpt-2-storyteller-tpu) |
| 43–48 | adilshamim8 101 (0.94789), avikdas567 (0.94620), ravi20076 baseline (RealMLP 0.94568), mpwolke RF (AUC computed on 0/1 labels, invalid), philippsinger TabPFN-3.5 (no CV), nina2025 EoS (1) (CatBoostRegressor, no CV) | various | – | as noted | baselines | – | low | Y | see CSV |

### D. EDA and preprocessing

| Rank | Notebook | Author | Key finding (evidence) | Link |
|---|---|---|---|---|
| 49 | Deep EDA: Original Data & Artifacts (most votes, 60) | evgendvorkin | Exact `account_balance_usd` matches with the original: 593,794 train rows (84.8%) and 254,622 test rows. Matched balances carry a weak echo of the original label (2.089% fraud vs 1.665%). Train/test reuse frequencies correlate at 0.985. Digit endings carry signal: hours ending .03 have OR 1.73 and cents .49 have OR 1.32, both held-out confirmed. (log) | [link](https://www.kaggle.com/code/evgendvorkin/s6e11-deep-eda-original-data-artifacts) |
| 50 | Does the Original 20k Help? Measured | sameershaikh27 | Appending the original rows costs −0.00024, weighting them 5× costs −0.00187, and using them as a teacher costs −0.0154. (log) | [link](https://www.kaggle.com/code/sameershaikh27/s6e11-fraud-does-the-original-20k-help-measured) |
| 51 | Synthetic vs Original: Does It Help? | zfayfay | Appending the original changes CV by −0.00016. (log) | [link](https://www.kaggle.com/code/zfayfay/s6e11-synthetic-vs-original-does-it-help) |
| 52 | PlaygroundS6E11 Public EDA V1 | ravi20076 | Adversarial AUC train vs test ≈ 0.50; train or test vs original ≈ 0.78–0.79 (linear detector). Rounded-value TE was the idea behind the digit keys. (log) | [link](https://www.kaggle.com/code/ravi20076/playgrounds6e11-public-eda-v1) |
| 53 | Deep-Dive EDA \| Comp & Original | simarbirsinghsandhu | Distribution comparison only. | [link](https://www.kaggle.com/code/simarbirsinghsandhu/deep-dive-eda-comp-original-dataset) |
| 54 | Fraud EDA \| The Data Behind the Data | hemingweb | Markdown only (log is empty): 97% of amounts exist exactly in the original; discrete columns look like the original sharpened at T≈0.7; balances whose integer part is a single GPT-2 token are missing from the synthetic data. That points to a GReaT/GPT-2-style generator. | [link](https://www.kaggle.com/code/hemingweb/s6e11-fraud-eda-the-data-behind-the-data) |

### E. Forks and re-used stacks

| Rank | Notebook | Author | Public LB (claim) | CV (log) | Relation | Overfit Risk | Link |
|---|---|---|---|---|---|---|---|
| 55 | INTRO TO PLAYGROUND \| 0.95300 | mzishran | 0.95300 | backbone 0.952565 (Part 12) | clone of areebbb v12: 0.9 × [0.65 wide LM + 0.35 Part 9] + 0.1 megayak | med | [link](https://www.kaggle.com/code/mzishran/s6e11-intro-to-playground-0-95300) |
| 56 | Public OOF Stack Write-up \| CV 0.95210 | mojjeed | – | 0.952103 | pooled public OOF (90 members), fixed C | low | [link](https://www.kaggle.com/code/mojjeed/s6e11-public-oof-stack-write-up-cv-0-95210) |
| 57 | 71-Model Multi-Paradigm Sovereign Stack | amanatar | – | 0.952083 (ridge) | pooled public OOF | med | [link](https://www.kaggle.com/code/amanatar/s6e11-71-model-multi-paradigm-sovereign-stack) |
| 58–59 | Part 8 \| Two Stacks, One Blend \| LB 0.95235 *(user-submitted)* and Two Stacks + Digit CNN 0.95226 | queyrusi | 0.95235 / 0.95226 | 0.952057 (65-member stack, Part 8 log) | **copy of goodpjw2008 Part 8** (same slug and title); the CNN notebook adds a 10% digit-CNN | low-med | [link](https://www.kaggle.com/code/queyrusi/s6e11-part-8-two-stacks-one-blend-lb-0-95235) |
| 60 | Digit-Trie + GLM + Probit Stack \| 0.952+ | nilanjansaha123 | 0.952+ | 0.952017, but the pool contains stack-of-stack OOFs | pooled stack plus hand-tuned extrapolation | high | [link](https://www.kaggle.com/code/nilanjansaha123/s6e11-digit-trie-glm-probit-stack-0-952) |
| 61 | Digit keys + TabPFN + PublicStack \| 0.95212 | sadamtorres | 0.95212 | 0.95193 | public stack + TabPFN; its 10-fold members sit on a different split | low-med | [link](https://www.kaggle.com/code/sadamtorres/s6e11-digit-keys-tabpfn-publicstack-lb-0-95212) |
| 62 | OOF Stack \| CV 0.95152 \| LB 0.95137 | masayakawamata | 0.95137 | ≈0.95152 (inferred from log) | LR stack; removing GPT-2 costs 0.000686 (log) | low | [link](https://www.kaggle.com/code/masayakawamata/s6e11-oof-stack-cv-0-95152-lb-0-95137) |
| 63 | Pooled Stack + Fusion \| 0.95196 | areebbb | 0.95196 | 0.951167 | early pooled stack | med | [link](https://www.kaggle.com/code/areebbb/s6e11-pooled-stack-fusion-lb-0-95196) |
| 64–65 | 96-Key Digit-Trie + GPT-2 Full-Refit Hybrid; Digit-Trie TE Joint GLM Nested Stack | nilanjansaha123; lazyyeou | – | 0.951100; 0.951023 | **sidhaarthshree engine reused almost verbatim**; identical 0.25 × 4 hill-climb weights | low-med | see CSV |
| 66 | Digit TE + Joint GLM, 36 Model Stacked 0.95171 | tudorbeloiu | 0.95171 | UNVERIFIED (empty log; fold seed 67) | pooled | low-med | see CSV |
| 67 | Fraud Pool Stacking v4 | robotoil | 0.95254 (md) | **UNVERIFIED: the "nested CV" values are hard-coded prints, and the log says the data was not attached** | none | med-high | see CSV |
| 68 | LB 0.95330 \| Ahh Shit! Here we GO AGAIN | mzishran | 0.95330 | none | byte copy of Strike 9 (SHA f4a7a4f8…) | high | see CSV |

---

## 2. Lineage and families

Lineage was established from `dataset_sources`/`kernel_sources`, from SHA-256 constants hard-coded in the notebooks, from identical code and identical weights, and from the authors' own credits.

```
F3  TARGET-FIRST LANGUAGE MODEL (independent new model type)
Chris Deotte, S6E10 1st place ("TFMs and LLMs with tabular data")
 ├─ masayakawamata / Matapanino: GPT-2 small target-first, CV 0.95003 (log)
 │    dataset masayakawamata/s6e11-gpt2-target-first-oof  → in every wide stack ("MS")
 │    └─ goodpjw2008: GPT-2 seed 2026 (OOF 0.95014, md; test side fold-0 only) → "G26"
 ├─ megayak: compact-row target-first LM, OOF 0.950428 (log)
 │    dataset megayak/s6e11-target-first-lm ("LM")
 │    └─ goodpjw2008: compact LM seed 7, 5 folds ("LM7"/"L7F")
 ├─ mojjeed: K9 GPT-2 Storyteller on TPU (fold 0 0.94898, log)
 └─ moranzavdi: "GPT-2 medium 5-fold" (claimed, private)

F2  DIGIT-KEY / PER-VALUE TE + SHALLOW TREES + GLM-BOOST (independent pipelines)
 wguesdon (15-leaf), ravi20076 (rounded-value TE), alexchilton (first decimal digit)
 └─ goodpjw2008 Parts 1–5 (per-value TE, 4-leaf, digit keys cents/int/int10/int(10x))
     ├─ sidhaarthshree self-trained engine ─┬─ nilanjansaha123 96-key (fork)
     │                                      └─ lazyyeou nested stack (fork, same 0.25×4 weights)
     ├─ megayak GLM-boost (trees from GLM logit) ─┬─ nirmalpatel02 (near copy)
     │                                            ├─ georgymamarin GLM-offset trees
     │                                            └─ goodpjw2008 Part 6 gboost.py (megayak code)
     ├─ aphoristicartist, arizalfirdaus123, ektarr, sadamtorres, tudorbeloiu, soichiroshido (variants)
     └─ masayakawamata TE/XGB/LogReg single members

F1 + F4  POOLED PUBLIC-OOF WIDE STACKS (all share StratifiedKFold(5, shuffle, rs=42))
 goodpjw2008 OOF bank / series-artifacts + alexchilton bank + malyshevdanil pooled-stack-v9 + masayakawamata …
 ├─ goodpjw2008 Part 6 → 7 (GPT-2) → 8 (two stacks) → 9 → 10 (+public file) → 11 (200 members) → 12 (201, + megayak LM; 0.952565 log)
 │    └─ queyrusi Part 8 (copy) → queyrusi Two Stacks + Digit CNN
 ├─ sameershaikh27 Wide Pooled Stack (0.95253 log) → goodpjw Part 11 and dhananjayk2609 Part 4 (0.95259 log)
 ├─ alexchilton Shallow-Tree Stack (0.95257 log), yashteotia (0.95262 log), dariushafshar (0.952312 log)
 ├─ mojjeed write-up (0.952103), amanatar 71-model (0.952083), nilanjansaha123 probit, areebbb pooled (0.951167)
 └─ robotoil v4 (hard-coded numbers, not reproducible)

F5  PUBLIC-LB LADDER (no OOF; all built on F1 outputs)
 goodpjw Part 12 wide_lm_stack_test.npy (b37471e6…) + part9_test.npy (e8992053…)
 └─ "FSL 65/35" = 0.65 L(wide) + 0.35 L(Part 9): malyshevdanil FSL (early versions), lucifer19 V22, tuboa2
     └─ areebbb v12 = FSL + 10% megayak shallow tree (0.95300) ≡ mzishran 0.95300 (clone)
         └─ moranzavdi Strike 2…9 (private local stages + LB-gradient ascent) → Strike 9 = 0.95330 (sha f4a7a4f8…)
             ├─ mzishran 0.95330 (byte copy); areebbb v13 0.95330, v15 0.95333 (step away from MLP/GB bags)
             ├─ jamaluddin99 0.6·areebbb(0.95333) + 0.4·S9 → 0.95333
             └─ amanatar Strike 10 = S9 + 1.5·d(0.95337) + 0.5·d⊥(0.95334) → 0.95340 (sha 12b525b8… / 62e5247e…)
                 ├─ malyshevdanil FSL v7: Apex + 0.2(Apex − S9) → 0.95341
                 ├─ samanyu1808: S10 + 0.12/0.15(LM − S9) → 0.95343
                 ├─ areebbb v16: S10 + 0.12(LM − S9) → 0.95343
                 └─ goodpjw2008 LM Ladder Part 1: S10 + 0.6(S10−S9) + 0.12(LM−S9) + 0.06(L7−S9) → 0.95346
                     └─ areebbb v17 (−0.05 MLP, −0.025 GB) → 0.95347 → v19 (LM 0.12→0.09) → 0.95348
                         ├─ daoviet: + 0.05(GPD − S9) → 0.95351 (GP+DVAE; outputs a precomputed file)
                         └─ goodpjw2008 LM Ladder v2: both LMs at 0.09 + 0.06(G26 − MS) → 0.95354
                             └─ saamhm EDA|blend: 80% of these ladder files + 20% own XGB/Cat

F6  0.952x-ERA SUBMISSION BLENDS
 goodpjw Part 10 (0.95239) + amanatar Sovereign Fusion (re-emitted file)
 ├─ malyshevdanil Getting Started: 0.6 Sovereign + 0.4 Part 9/10 (0.95239)
 └─ nina2025 EoS 4 (h_blend of Part 10 / Sovereign / Getting Started); EoS 5, 7, 8 (h_blend of LB-named files)
 slimypunk03 (99% of an unattributed 0.95240 file); sameershaikh27 public fusion (no OOF)
```

**The two named series**
- **goodpjw2008 "Part N".** Parts 1–12 are versions of a single notebook, now titled Part 12. "Part 7 | GPT-2 + MLP Stack" (CV 0.95206 / LB 0.95222) and "Part 8 | Two Stacks, One Blend" (0.95199 / 0.95235) are old versions; the numbers come from the version table in Part 12's markdown, and Part 7's stack value 0.952075 is in the Part 12 log. Part 8's only standalone public copy is queyrusi's. The LM Ladder notebook is a separate, later notebook by the same author.
- **nina2025 "EoS".** EoS (1) is a CatBoost baseline. EoS (4), (5), (7) and (8) are h_blends of public submission files. EoS (2) "high speed h-blend" is no longer listed publicly.
- **Not public any more.** The user-listed "Three Ladders, Two Steps" and goodpjw2008 Parts 7, 8 and 10 exist only as versions or renamed notebooks.

**Genuinely independent model-training pipelines**
- goodpjw2008 Part series
- megayak
- masayakawamata (GPT-2; TE members)
- sidhaarthshree
- aphoristicartist
- arizalfirdaus123
- georgymamarin
- yekenot RealMLP
- wguesdon
- soichiroshido
- mehreenrahman
- mojjeed K9 GPT-2
- daoviet GP+DVAE (claimed, but only predictions are shipped)
- philippsinger and slimypunk03 TabPFN-3.5 runs
- the baselines in category C

Everything at or above 0.95330 public is a test-side combination of these pipelines' outputs.

---

## 3. What the strongest public approaches actually do

1. **The data is a GReaT/GPT-2-style synthetic copy of a nearly logistic original.**
   - On the original 20k rows, a logistic regression beats LightGBM: 0.9435 vs 0.9302 (VERIFIED, Part 12 log).
   - megayak's analysis (markdown) fits a *label-first* generator. `is_fraud` is drawn first, then each field is written conditionally at temperature ≈0.7. Under that fit, per-value fraud rates follow Bayes' rule on the original's class-conditional distributions.
   - **Consequence:** every exact value, and every digit or token of every number, carries label information that no smooth function of the number recovers.
2. **Features.**
   - Out-of-fold target encoding of every column treated as categorical, plus digit keys (cents, `int(x)`, `int(x/10)`, `int(10x)`, leading digits, GPT-2 token keys) and value counts.
   - Encodings are fitted with an inner 5-fold split and smoothing 20–100.
   - Part 12's markdown says digit keys lift every model family by 0.0008–0.0017.
3. **Models.**
   - Very shallow trees: 3–4-leaf LightGBM or depth-2 XGBoost (`num_leaves` sweep in Part 12's markdown).
   - Sparse joint GLMs.
   - **GLM-boost**: LightGBM/XGB started from a GLM logit via `init_score`/`base_margin`. It is the best single tabular member: bag 0.951506 in the Part 12 log; per fold the GLM goes from about 0.9494 to 0.9504 after boosting (megayak log).
   - RealMLP (≈0.950).
   - **The target-first LM.**
4. **What the "LM ladder" / GPT-2 technique is, concretely. There are two separate things.**
   - **(a) The target-first GPT-2 classifier** (Chris Deotte, S6E10 1st place):
     - Serialise each row as text: `"is_fraud is True, amount_usd is 61.16, …<|endoftext|>"`, with a shuffled feature order.
     - Pre-train a GReaT replica on the original dataset, then fine-tune GPT-2 small per fold on the competition rows, with the label as the first token.
     - At inference, score the row text under "True" and under "False", log-sum-exp over 10–30 feature orders, and apply Bayes' rule with the fold prior to get log-odds.
     - It reaches only ~0.950 alone (VERIFIED 0.9500272). Its errors differ from the trees' (rank corr 0.9598 with GLM-boost, log), so it is the most valuable stack member: +0.00041 in nested CV per Part 7's markdown, and removing it costs 0.000686 in masayakawamata's stack log.
     - **HYPOTHESIS:** it works because the competition generator is itself a label-first LM, so a second LM imitating it recovers the token-level likelihood ratio directly.
   - **(b) The "ladder".** This is a public-LB hill-climb in logit-rank space. It takes the best public file A (Strike 10) and the common base F (Strike 9) and adds k·(A − F) extrapolation plus small "steps" k·(M − F) toward or away from members M (the LMs, MLP/GB bags, GP+DVAE). A step is kept when the public LB rises by 1–3e-5.
   - Every rung after 0.95300 is a public-LB probe. The base files have no OOF, and Strike 9 comes from an undisclosed local pipeline.
5. **Wide pooled stacks.** 60–280 public same-split OOF members go into a logistic regression solved to convergence (C≈0.01), scored by nested CV. The best verified figures are 0.95252–0.95262 (logs: dhananjayk2609, yashteotia, alexchilton, goodpjw2008 Part 12, sameershaikh27).

**Which parts are private-robust and which look LB-overfit**
- **Robust:** per-value and digit TE, shallow trees, GLM-boost, the target-first LM, and nested-CV wide stacks.
- **A second LM seed** (G26) helps on CV in all 5 folds (markdown) and is the one ladder move with OOF support.
- **LB-overfit (strong evidence):**
  - alexchilton's ladder replay (VERIFIED, log) ran 100 draws of a simulated 20%/80% split of held-out rows. Greedy ladder steps gave a mean public gain of +2.22e-4, a mean private gain of −1.56e-4, a private gain in only 7% of draws, and a public–private correlation of −0.681.
  - areebbb and samanyu1808 report that every LB-winning move loses on the Part 12 OOF (−7.4e-5 to −14.7e-5).
  - The whole ladder from 0.95300 to 0.95354 (+5.4e-4) is within a few times the public-LB noise (authors put 1e-5 at noise level).

## 4. Weak public tricks, LB hacks and red flags
- **Extrapolation** A + k(A − B) between two LB-probed files (Strike 10, FSL v7, LM ladder). It has no OOF and amounts to gradient ascent on the 20% public split.
- **nina2025 h_blend.** Per-row sorted-position weight corrections, hand-tuned, applied to raw (un-ranked) probabilities of files named by their LB score.
- **Blends of blends.** jamaluddin99, saamhm (which feeds its own earlier output back in), Getting Started, and slimypunk03 (99% of an unattributed file).
- **Re-emitted frozen files** presented as solutions: moranzavdi, amanatar Podium/Sovereign, daoviet (its "verification confirmed" print tests nothing), and mzishran (byte copy).
- **Fabricated or hard-coded metrics:** robotoil (nested CV printed as literals with no data attached), daoviet ("Local CV 0.95378" for a test-only extrapolation), and mpwolke (AUC computed on 0/1 predictions).
- **Split mismatch and stack-of-stacks leakage in pools:** sadamtorres' 10-fold members, and pools that contain `18_blend_pooled2` or `public-stack-v10`. Several members early-stop on their scoring fold (megayak, arizalfirdaus123, nirmalpatel02), which inflates their CV slightly.
- **Original data as training rows:** consistently negative. Appending costs −0.00016 to −0.0003, and 5× weighting costs −0.0019 (logs). It is useful only as a GReaT pre-training corpus for the LM, and possibly through exact-value reuse.

## 5. Ideas that look unexplored or under-explored (HYPOTHESES)
- **A larger or different target-first LM** trained to convergence on all 5 folds (GPT-2 medium is only claimed, privately), more feature orders (30 vs 10), several seeds averaged. The second seed was the only CV-backed gain on the ladder.
- **Explicit generator-likelihood features.** Use the LM's per-field token log-likelihood ratios as features in shallow trees or the GLM, instead of only the summed log-odds.
- **Exact-match features against the original.** Original-label echoes for reused balances and amounts (evgendvorkin: 84.8% exact balance reuse; the matched rows carry a weak label echo). Per-value original class-conditional frequencies sharpened at T≈0.7, used as a Bayes prior feature (megayak's formula), not as appended rows.
- **Diversity outside the TE/tree/LM triangle.** GP+DVAE (daoviet, unverified) and the digit CNN were the only attempts; kNN on the TE space and TabPFN both lost public LB but gained a little CV.
- **Nested-CV-only final blends:** a CV-backed robust pick (wide stack + LM, ~0.9526 OOF) set beside the best ladder file, which several authors themselves recommend.

---

*Files: `research/notebooks/public_notebooks.csv` (68 rows, full per-notebook fields), `kernels_list_raw.csv` (all 325), `src/` (sources, metadata, logs), `_extract_group{1,2}.json` (raw per-notebook extraction).*
