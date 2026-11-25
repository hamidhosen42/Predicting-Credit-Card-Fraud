# Playground Series S6E11 - Predicting Credit Card Fraud: Official material and discussions

Research date: 2026-11-12. Read-only collection via Kaggle CLI 2.2.5 (`competitions pages`, `competitions topics list/show`, `competitions leaderboard`, `datasets metadata`).
Raw sources in `research/discussions/raw/`:
- `official_pages.txt` / `official_pages.json`: all 7 official pages (rules, Evaluation, Timeline, data-description, About the Tabular Playground Series, abstract, Prizes)
- `original_dataset_metadata.json`: the original dataset card
- `topics_list_*.json`: topic listings, `topic_<id>.txt|json` plus `topic_<id>_full.txt`: each topic with untruncated comments, `ALL_TOPICS_FULL.txt`
- `public_leaderboard_2026-11-12.csv`: public LB snapshot taken 2026-11-12 09:54 UTC

Labels used: **OFFICIAL FACT** (competition pages/rules), **ORGANIZER CLARIFICATION** (Kaggle staff in the forum), **INFERRED** (series convention or derived), **PARTICIPANT CLAIM** (forum post, not verified by us), **UNVERIFIED**.

Base URL: https://www.kaggle.com/competitions/playground-series-s6e11 (pages: `/overview`, `/data`, `/rules`, `/leaderboard`, `/discussion/<id>`).

---

## 1. Competition breakdown

| # | Item | Fact | Label | Source | Practical impact |
|---|---|---|---|---|---|
| 1 | Objective | "Your Goal: Predicting credit card fraud." Binary target `is_fraud`; predict a probability. | OFFICIAL FACT | /overview (abstract, Evaluation) | Binary classification. Only the ranking matters (see metric). |
| 2 | Metric | "Submissions are evaluated on area under the ROC curve between the predicted probability and the observed target." | OFFICIAL FACT | /overview (Evaluation) | Rank-only metric: calibration, thresholds and class weights matter only through ranking. Rank averaging and rank/logit stacking are safe. Monotone transforms of a submission do not change its score. |
| 3 | Submission format | CSV with header `id,is_fraud`; one probability per test `id` (example ids start at 699960). | OFFICIAL FACT | /overview (Evaluation) | 299,984 test rows + header (local `data/sample_submission.csv` has 299,985 lines). Twelve LB teams sit at exactly 0.5, which looks like broken or constant submissions (INFERRED). Check the row count, id alignment, and that no NaN values are present. |
| 4 | Data | train.csv (with `is_fraud`), test.csv, sample_submission.csv. "The dataset for this competition (both train and test) was inspired by the Credit Card Fraud Detection 2026 [dataset]. Feature distributions are close to, but not exactly the same, as the original." | OFFICIAL FACT | /data | Local check: train has 699,960 rows and test has 299,984 rows. The columns are 13 numeric features, 5 categorical features, 6 booleans, `id` and the target. |
| 5 | Synthetic generation | The About page says Playground datasets are "synthetically generated from real-world data". The S6E11 data page says the data was "inspired by" the original. | OFFICIAL FACT | /overview (About the Tabular Playground Series) | Synthesizer artifacts can be present: digit/rounding patterns and inherited odd category pairs. See the discussions below. |
| 6 | Original dataset | **Credit Card Fraud Detection 2026** by uditjain13: https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026. Card text: 20,000 rows, 26 columns, 339 frauds (1.70%), no missing values, CC0. "This dataset is fully synthetic, generated with NumPy (see gen.py)". | OFFICIAL FACT (link from the data page); the card details come from the dataset metadata | /data; `raw/original_dataset_metadata.json` | So the competition data is synthetic data generated from synthetic data. The original's labels come from a NumPy formula, and participants report that this formula is close to logistic. The original is allowed as external data (public and free). One participant says gen.py is missing from the download (PARTICIPANT CLAIM). |
| 7 | Daily submissions | "maximum of ten (10) Submissions per day." | OFFICIAL FACT | /rules 2.2.a | 10 per day. The team currently has 9 left today (CLI `submission-limits`: 1 used today, 9 lifetime). |
| 8 | Final selections | "up to two (2) Final Submissions for judging." If none are selected, Kaggle selects automatically. | OFFICIAL FACT | /rules 2.2.b, 3.18c | Two slots. Community advice: one slot for the best nested-CV choice and one for a diverse hedge. |
| 9 | Public/private split | The rules say the Public LB uses "a representative sample of the test data" and that the Private LB determines the final standing. **No percentage appears in the pages the API returned.** | OFFICIAL FACT (that a split exists); **INFERRED ~20% public / 80% private** | /rules 3.1a, 3.18e-f; the percentage follows Playground convention, and a participant also says the public board scores "about 60,000 test rows" (≈20% of 299,984) and "the public 20%" (#757897, #755149) | The public board scores about 60k rows, which includes only about 1,000 positives at a 1.67% rate (INFERRED). LB noise is therefore large compared with the gaps between top scores. Check the exact percentage on the /leaderboard page in a browser (UNVERIFIED here). |
| 10 | Timeline | Start Nov 1, 2026. Entry deadline, team merger deadline and final deadline are all **Nov 30, 2026 11:59 PM UTC**. | OFFICIAL FACT | /overview (Timeline); CLI deadline 2026-11-30 23:59 | 18 days remain as of 2026-11-12. Mergers are possible until the end, subject to the submission-count rule. |
| 11 | Prizes | 1st-3rd: choice of Kaggle merchandise. Merchandise is awarded only once per person in the series, so earlier winners are skipped. | OFFICIAL FACT | /overview (Prizes); rules 1.5 | Low stakes. Playground competitions usually award no medals or points (INFERRED, series convention). |
| 12 | Team size | Maximum 3. Team leaders can merge, but the combined team's submission count must be ≤ 10 × days the competition has been running, as of the merger deadline. | OFFICIAL FACT | /rules 2.1 | A merge late in the competition is fine if the combined count is within the cap. |
| 13 | External data / tools | External data is allowed if it is "publicly available and equally accessible ... at no cost" or meets the Reasonableness standard. AutoML is allowed with a proper license. LLMs are allowed subject to Reasonableness. | OFFICIAL FACT | /rules 2.6 | The original dataset, public OOF banks (e.g. Kaggle datasets with GPT-2 OOF predictions) and pretrained LMs/TFMs are allowed. |
| 14 | Data license | CC BY 4.0. Competition use and commercial use are both checked. | OFFICIAL FACT | /rules 1.7, 2.4 | No restriction on modelling use. Do not redistribute the data to non-participants (2.4.b). |
| 15 | Code sharing | No private sharing outside teams. Public sharing must happen on the Kaggle forum or notebooks for this competition and is deemed licensed under an OSI license. Open-source code must use OSI licenses that allow commercial use. | OFFICIAL FACT | /rules 3.5d, 3.6 | Using public notebooks and prediction files is legal. Sharing with another team privately is not. |
| 16 | Code / notebook requirement | No code-competition constraint is stated, so file submissions are allowed (a Submission "may be made as a model, notebook, prediction file..."). Winners must deliver training and inference code plus documentation. Winner license: None. | OFFICIAL FACT | /rules 1.6, 2.5, 2.8, 3.18h | Offline compute of any size is allowed. Keep reproducible code in case you finish in the top 3. |
| 17 | Tie-break | "In the event of a tie, the Submission that was entered first to the Competition will be the winner." | OFFICIAL FACT | /rules 3.7b | This matters because many teams share identical scores (36 teams at 0.95347 publicly). Among identical private scores, the earlier submission ranks higher. |
| 18 | Accounts | One Kaggle account per person. | OFFICIAL FACT | /rules header | - |
| 19 | Sponsor | Google LLC. | OFFICIAL FACT | /rules 1.2 | - |
| 20 | Teams entered | 1,567 teams (CLI, 2026-11-12). 1,569 rows in the LB snapshot. | OFFICIAL FACT (API) | `competitions list` | - |

## 2. Rules (condensed, competition-specific section 2 + key general rules)

- **2.1 Team limits:** maximum team size is 3. Mergers are allowed, with the submission-count cap of daily limit × days elapsed.
- **2.2 Submission limits:** 10 per day. Up to 2 final submissions.
- **2.3 Timeline:** as shown on the Timeline page. All deadlines are Nov 30, 2026 23:59 UTC.
- **2.4 Data:** CC BY 4.0, commercial use allowed. Data-security obligations apply.
- **2.5 Winner license:** None.
- **2.6 External data and tools:** allowed if public, equally accessible and free, or if it passes the Reasonableness test. The rules mention LLMs explicitly, and a small subscription is acceptable. AutoML (AMLT) is allowed.
- **2.7 Eligibility:** employees of Kaggle or Google may participate but cannot win prizes.
- **2.8 Winner obligations:** deliver the code, a description of the environment and the documentation.
- **3.5d / 3.6:** no private sharing. Public sharing only on Kaggle. Only OSI-licensed open source may be used.
- **3.7:** the Private LB decides the final ranking. Ties go to the earliest submission.
- **3.18a:** "The Competition Data will contain private and public test sets. Which data belongs to which set will not be made available to Participants."

## 3. Organizer clarifications

| Date | Who | Where | Statement | Label | Impact |
|---|---|---|---|---|---|
| 2026-11-03 | Yao Yan (@yanyao23). Kaggle staff and Playground host (INFERRED from the content of the reply. The CLI `hosts` call returned 403, so we could not verify host status) | [#754659](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/754659) | "Starting next year, we'll include a wider variety of questions and introduce additional metrics." | ORGANIZER CLARIFICATION | Nothing changes for S6E11. The metric stays ROC AUC. |

No organizer post anywhere in the forum covers data generation, the public/private split, leakage, the original dataset, or the semantics of account_balance_usd. Topic [#756689](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/756689) (balance before or after the transaction) and topic [#758315](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/758315) (why ROC rather than PR) have **no organizer answer**.

## 4. Discussions

**Forum inventory: 17 topics in total** (same 17 ids under sort orders new, hot, top, recent and active; page 2 is empty). All 17 were read in full, and the full text is in `raw/`. Leaderboard ranks come from the public LB snapshot of 2026-11-12 09:54 UTC and were matched by team name, so treat them as approximate. The structured table is `important_discussions.csv`.

### 4.1 Validation, CV vs LB, LB noise

| Topic | Author (LB rank) | Key claim / numbers | Reliability | Implication |
|---|---|---|---|---|
| [#755149 Score ladder](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755149) | Yash Teotia (172) | Ladder on SKF(5, shuffle, rs=42): LR 0.94187, LGBM-31 0.94663, LGBM-4 0.94771, +nested TE 0.94884, +digit keys 0.95031, +TE seed bag 0.95051, +GLM-init boosting 0.95106, stack 0.95110 (public 0.95110). Resampling public-sized 60k sets: one submission moves ±0.003 (1 sd), and the difference between two close models moves ±0.0003. Per-step "later step ahead" rates: digit keys 100%, seed bag 81%, final stack 61%. | PARTICIPANT CLAIM backed by a public notebook (reproducible) | Use the shared SKF(5, shuffle=True, random_state=42) folds so public OOF banks align with ours. Choose finals by CV. |
| [#757897 Probing public board](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/757897) | Yash Teotia (172) | Simulation: tilts chosen on the public LB gain +0.00027 on public rows and lose -0.00010 on private rows (60 runs, 278-model stack, nested CV 0.95261). Stacks agree to 21e-4 on train but differ by 78e-4 on test. | PARTICIPANT CLAIM, public code | Climbing the public LB by about 3e-4 through repeated submissions is noise and slightly hurts the private score. |
| [#756403 CatBoost dominates?](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/756403) | Deepak Kumbhar (684) | CV vs public LB: CB 0.94484/0.94496, LGBM 0.94034/0.94053, XGB 0.93432/0.93700, RF 0.91921/0.91741 | PARTICIPANT CLAIM | CV and LB agree well for single models (gap of 0.003 or less). |
| [#755019 Stuck](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755019) | Mohammed Majeed (237) | Fold AUC ranges from about 0.944 to 0.955. Hill-climbing nested CV 0.95050 scored 0.95112 on the public LB. A 120+ model stack reached nested CV 0.952116 ("selection-biased"). | PARTICIPANT CLAIM | Fold variance is far larger than the gains from late-stage ideas. Use paired, per-fold comparisons. |
| [#755729 EDA](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755729) / [#755884 CV benchmark](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755884) | Ιωάννης Σταμελιάς (1322) | Adversarial validation of early vs late rows gives AUC 0.50015, so there is no drift with id. The CV benchmark results are images and could not be read (UNVERIFIED). | PARTICIPANT CLAIM | Stratified random K-fold is appropriate. |

### 4.2 Original dataset usage

| Topic | Key claim | Reliability | Implication |
|---|---|---|---|
| [#754664 Reading list](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/754664) (Georgy Mamarin, 483) | The source is NumPy-synthetic. gen.py is absent from the archive. | Card text verified. gen.py absence is a PARTICIPANT CLAIM | The formula cannot be copied and has to be learned. |
| [#755149](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755149) | An LR trained only on the 20k original rows scores 0.934 AUC on the 700k train rows. Inside the original, LR beats LGBM (0.945 vs 0.921). | PARTICIPANT CLAIM | Labels look close to a logistic function of the features, so GLM-first models and shallow trees work well. |
| [#755019 comment](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755019) (Georgy Mamarin) | Using an LGBM teacher trained on the original as a feature lowered OOF from 0.945091 to 0.941420, and it was worse in all 5 folds. No exact full-row matches exist between the original and the competition data. | PARTICIPANT CLAIM (notebook section 8) | Do not use the original as a teacher feature. Adding the rows or using them for target encoding is still untested in the forum (open question). |
| [#754866 Inconsistency](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/754866) | The odd channel×device pairs also exist in the original (POS/Windows PC 659, Online/POS Terminal 1,101). | Reproduced by a second participant | These pairs are inherited generator behaviour. Do not clean them. |

### 4.3 Data and generation artifacts, leakage, duplicates

| Topic | Key claim | Reliability | Implication |
|---|---|---|---|
| [#755019](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755019), [#755149](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755149) | **Digit features** (integer part, int/10, tenths, cents, leading digits of numeric columns) add about +0.0015 to +0.0026 AUC. They were the largest single feature-engineering gain. Credited to goodpjw2008. | PARTICIPANT CLAIM by two independent posters | This is a generation artifact, possibly from the synthesizer's rounding or likelihood structure. It is a core feature family. |
| [#755149](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755149) | Target encoding fitted on all of train before splitting gives a fake fold-0 score of 0.981. TE must be nested out-of-fold. | PARTICIPANT CLAIM | This is a leakage trap in our own pipeline, not in the data. |
| [#755729](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755729) | 0 contradictory labels and 0 exact or near-duplicate rows between train and test. No id-order drift. cvv_retry_count step function: 0.93% / 8.75% / 41.73% fraud at 0 / 1 / 2 retries. | PARTICIPANT CLAIM | No duplicate- or leak-based exploit is known. Rare boolean flags are strong. |
| [#756689](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/756689) | Does account_balance_usd come before or after the transaction? Unanswered. | Open question | Not relevant to synthetic AUC. The EDA comment in #755019 shows correlation ≈0.001 with the target. |

### 4.4 Feature and model ideas

| Idea | Evidence (thread) | Reliability |
|---|---|---|
| Tiny trees (4 leaves, depth 2-3) beat 31 leaves (+0.00108) | #755149, #755019 | PARTICIPANT CLAIM by two posters. ZavodRobotov argues for deeper trees, without numbers |
| Nested per-value target encoding (+0.00113), 3-seed bagging of the encodings (+0.00019) | #755149 | PARTICIPANT CLAIM |
| Boosting from a GLM: LGBM `init_score` = logit of an LR fitted on the encodings (+0.00056). Use `solver="newton-cholesky"`, because lbfgs stopped unconverged at 34 iterations | #755149 (credited to megayak) | PARTICIPANT CLAIM |
| 13 pair keys (merchant_category × risk score, foreign × IP mismatch...) help the GLM (+0.00035 on fold 0) but barely help the boosted model | #755149 | PARTICIPANT CLAIM |
| CatBoost grow_policy=Depthwise | #756403 | Suggestion, no numbers |
| TabPack, RealMLP, TabM, TabICL, TabPFN as sources of diversity | #754719, #755019, #756276 | RealMLP alone scored 0.94296 OOF (#755019). The rest are untested in the forum |
| XGBoost adds nothing next to an LGBM bag (rank corr 0.997) | #755149 | PARTICIPANT CLAIM |

### 4.5 LM / GPT-2 trend ("LM ladder")

| Thread | Claim | Reliability |
|---|---|---|
| [#755149 update](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755149) | In a pooled stack of 72 public models, leaving out masayakawamata's single **GPT-2 classifier** costs -0.0004 nested CV. Any other single source costs about -0.0001 or less: "One GPT-2 model is worth more than 70 tree and GLM variants together, because its mistakes are different." | PARTICIPANT CLAIM, public notebook. A Kaggle dataset `masayakawamata/s6e11-gpt2-target-first-oof` ("S6E11 GPT-2 Target-First OOF and Test Predictions") exists (verified with the CLI `datasets list`) |
| [#757897](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/757897) | The top-ranked "Strike 9" stack includes non-public models, among them "a GPT-2 medium". | PARTICIPANT CLAIM |
| [#755019](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/755019) | GPT-2 *embeddings* hurt: LR on the embeddings scored 0.91695, and PCA features in LGBM scored 0.94682 against 0.95036. Reproducing a GPT-2 "reverse prediction" model in the style of Chris Deotte: one user got <0.90 with gpt-small. The author's GPT-2 added about +0.0001 to the ensemble. | PARTICIPANT CLAIM |
| [#756276](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/756276) | Chris Deotte's S6E10 1st-place writeup is titled "TFMs and LLMs with tabular data". His code for 6 past Playground solutions is open-sourced. | Verifiable via the linked repos |
| [#758312](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/758312) | The public reference at 0.95347 is Areeb Ali's v17 "Three Ladders, Two Steps", built from public prediction banks. | PARTICIPANT CLAIM |

The phrase "LM ladder" never appears in the forum. The only forum links to "ladder" naming are the notebook title "Three Ladders, Two Steps" (#758312) and Yash's "score ladder". For the ladder internals, see the notebooks research. Overall finding: a GPT-2 fine-tuned as a classifier on serialized rows is weak alone but gives the most valuable diversity in stacks. GPT-2 embeddings used as features do not help.

### 4.6 Stacking and blending

| Thread | Claim | Reliability |
|---|---|---|
| #755149 | Logistic stack on logit-ranks over 72 public plus own models: nested CV 0.95214, public 0.95200 | PARTICIPANT CLAIM |
| #757897 | Wide stack of 278 models: nested CV 0.95261. Averaging two independent stacks: CV 0.95262, public 0.95306. The stack has 139 positive and 139 negative weights, which amplifies differences on test. | PARTICIPANT CLAIM |
| #758312 | The reference uses rank-logit extrapolation with negative coefficients. Choosing weights from the public score may overfit. | PARTICIPANT CLAIM / caution |
| #756403 (Tilii) | GBDTs are not diverse from each other. Add NNs and TFMs. "Stay away from all the super-blends." | Experienced-participant opinion |
| #756403 (Georgy) | Measure diversity with a fixed 90/10 OOF blend, scored per fold. | Method suggestion |
| #755019 | Ensembling GBDTs with digit features adds only +0.00014. | PARTICIPANT CLAIM |

### 4.7 Metric questions
- [#754659](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/754659): complaints about the ROC AUC monotony. The organizer reply is covered in Section 3. ZavodRobotov claims AUC is dominated by edge values (opinion).
- [#758315](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/758315): why not PR-AUC? No reply.

### 4.8 Submission errors
No forum topic covers submission errors (none found among the 17 topics). The LB has 12 teams at exactly 0.5 (INFERRED: constant or broken files).

### 4.9 Low-relevance topics (recorded for completeness)
#757281 (a question about best single-model CV, no replies), #756348 (Kaggle Slayer agent code, MIT), #755591 (untuned CB 0.9460 > LGBM 0.9444 > XGB 0.9432).

## 5. Community consensus vs open questions

**Consensus** (several independent participants, no contradicting evidence):
1. Stratified random 5-fold CV is reliable. There is no row-order drift, and CV tracks public LB within about 0.003 for single models.
2. Digit and rounding features of numeric columns are the largest feature-engineering gain, about +0.002.
3. The signal is nearly logistic or additive. Shallow trees, GLMs and GLM-initialised boosting are best among self-trained models (~0.951).
4. Target encoding must be nested out-of-fold.
5. GBDT families are mutually redundant. Diversity comes from different families, with the GPT-2 classifier the strongest reported.
6. The public LB, at about 60k rows, is too noisy to rank models closer than about 3e-4. Pick finals by (nested) CV.
7. The original dataset is synthetic. Its odd category combinations carry into the competition data.

**Open questions:**
- Do the original rows help as extra training rows or as a target-encoding source? This is untested in the forum. Only the teacher-feature recipe was tested, and it was negative.
- Are digit cues transferable signal or generator artifacts? Pengyi Peng asks this (#758312) without an answer. They are still useful for this leaderboard, because train and test share the same generator (INFERRED).
- How much private shake-up will hit the public-notebook score clusters (0.95347, 0.95330)?
- The exact public/private percentage (INFERRED 20/80).
- What account_balance_usd means. Unanswered and immaterial.

## 6. Leaderboard dynamics observations (public LB snapshot 2026-11-12 09:54 UTC, 1,569 teams)

- **Top score 0.95369** (ranks 1-2). Only 32 teams have ≥0.9535, 221 have ≥0.9530, 388 have ≥0.9520, 709 have ≥0.9500 and 1,360 have ≥0.9450.
- The top 221 teams span only 0.0007 AUC. That is about 2× the participant-estimated sd of a close-model difference (±0.0003) and far below the ±0.003 single-submission sd (#755149). **Expect heavy private reshuffling inside the top ~300** (INFERRED).
- The most common exact scores are 0.95347 (36 teams), 0.95330 (22), 0.95346 (17), 0.95285 (15), 0.95300 (14), 0.95239 (14) and 0.95348 (12). Per #758312 and #757897, these match public notebooks. On 10 Nov, 130 of 296 teams at ≥0.9520 shared ten exact scores (PARTICIPANT CLAIM). Copies of the same file get the same private score, and the tie-break then favours the earliest submission (OFFICIAL FACT, rule 3.7b).
- Scores at the self-trained level: a careful single pipeline reaches about 0.951 public. Pooled stacks of public OOF banks reach 0.952-0.9535. The gap between "own models" and the top is about 0.002-0.003, and almost all of it comes from stacking public prediction banks (PARTICIPANT CLAIM, #755149, #757897, #758312).
- In-forum author ranks (approximate): samsul hoque mondal 22, Areeb Ali (author of the 0.95347 reference) 48, Pengyi Peng 64, Ravi Ramakrishnan 102, IDENTITY 113, Yash Teotia 172, Mohammed Majeed 237, Optimistix 280, RafaBSDev 383, Georgy Mamarin 483, Vladimir Demidov 538, Tilii's team 551, Deepak Kumbhar 684, Alibay Alili 810.
