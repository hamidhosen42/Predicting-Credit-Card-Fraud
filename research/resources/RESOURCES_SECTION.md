# Resources Section: Kaggle Playground S6E11 (Predicting Credit Card Fraud)

Companion to `external_resources.csv` (146 verified rows) and `TOP_100_RESOURCES.md` (91 ranked rows; Low-relevance items left out).
**Verification rule.** Every item listed here had its URL appear in web-search results or a fetched page during this session (2026-11-12). Where a field could not be confirmed (authors, venue, stars, license), it is written as UNVERIFIED. GitHub star counts were not fetched, so stars are UNVERIFIED unless a third-party count was visible, and in that case the count is marked as such.

**Competition facts confirmed so far.** The competition page title is "Predicting Credit Card Fraud". The Kaggle page body is rendered by JavaScript and could not be read. A public S6E11 repository README (github.com/jamesaycheese/kaggle-credit-card-fraud) states:
- ROC AUC metric
- 699,960 train rows and 299,984 test rows
- 1.67% positive rate
- 24 features
- the data was synthesized from the Kaggle dataset **"Credit Card Fraud Detection 2026" by uditjain13** (https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)

A search snippet for that dataset describes about 20k synthetic transactions with roughly 1.7% fraud, including `velocity_score` and `merchant_risk_score`. Its full column list (for example `is_ai_generated_scam_attempt`) and its license still need to be checked on Kaggle.

---

## 1. Must-read papers (top 40)

Difficulty: L/M/H. Likely impact on this leaderboard: L/M/H.

| # | Paper | Authors | Year | Contribution | Why relevant here | Proposed experiment | Diff. | Impact | Link |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TabLLM | Hegselmann, Buendia, Lang, Agrawal, Jiang, Sontag | 2023 (AISTATS) | Serializes rows to natural-language text and fine-tunes or prompts an LLM | Basis of the "GPT-2 over serialized rows" features in the top public notebooks | 5-fold fine-tune of DistilGPT-2/GPT-2 on "feature is value" text, using the OOF logit as a stack feature | H | H | https://arxiv.org/abs/2210.10723 |
| 2 | LIFT | Dinh, Zeng et al. | 2022 (NeurIPS) | Fine-tunes a GPT on serialized samples with no architecture change | Shows that feature names and formatting affect results | Ablate serialization (names, rounding, column-order shuffling as augmentation) | H | H | https://arxiv.org/abs/2206.06565 |
| 3 | GReaT (LMs are realistic tabular generators) | Borisov, Sessler, Leemann, Pawelczyk, Kasneci | 2023 (ICLR) | DistilGPT-2 learns the joint row distribution | Gives an LM likelihood that can act as a density or generative-classifier feature | Class-conditional LMs; feature = log p(row given fraud) minus log p(row given legit), computed OOF | H | M |  https://arxiv.org/abs/2210.06280 |
| 4 | Enriching Tabular Data with Contextual LLM Embeddings | G. Kasneci, E. Kasneci | 2024 (arXiv) | Appends GPT-2 and RoBERTa row embeddings to XGBoost and CatBoost | Cheapest way to get LM signal into GBDTs | Frozen GPT-2 mean-pooled embeddings, PCA to 32 dimensions, appended to XGBoost features | M | M | https://arxiv.org/abs/2411.01645 |
| 5 | TP-BERTa | Yan et al. | 2024 (ICLR) | Relative-magnitude tokens for numeric values | GPT-2 BPE splits numbers poorly | Quantile-bin numerics into tokens before serializing | H | M | https://arxiv.org/abs/2403.01841 |
| 6 | XGBoost | Chen, Guestrin | 2016 (KDD) | Scalable GBDT | Core model | GPU XGBoost with native categoricals | L | H | https://arxiv.org/abs/1603.02754 |
| 7 | LightGBM | Ke et al. | 2017 (NeurIPS) | GOSS/EFB histogram GBDT | Core model; fast at 700k rows | LightGBM, plus a DART variant for diversity | L | H | https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf |
| 8 | CatBoost | Prokhorenkova et al. | 2017/18 | Ordered boosting and ordered target statistics | Leak-free categorical encoding with a different inductive bias | Declare categoricals, plus binned numerics, as cat_features | L | H | https://arxiv.org/abs/1706.09516 |
| 9 | TabM | Gorishniy, Kotelnikov, Babenko | 2025 (ICLR) | Parameter-efficient MLP ensembling | Best non-tree member for the stack | TabM with piecewise-linear embeddings on shared folds | M | H | https://arxiv.org/abs/2410.24210 |
| 10 | RealMLP / "Better by default" | Holzmuller, Grinsztajn, Steinwart | 2024 (NeurIPS) | Strong pre-tuned MLP and tuned GBDT defaults | The S6E2 winner used RealMLP; pytabkit gives quick baselines | pytabkit RealMLP_TD plus tuned-default GBDTs | L | H | https://arxiv.org/abs/2407.04491 |
| 11 | On Embeddings for Numerical Features | Gorishniy, Rubachev, Babenko | 2022 (NeurIPS) | Piecewise-linear and periodic numeric embeddings | Lifts MLPs and TabM | Feed PLE into the MLP and TabM | L | M | https://arxiv.org/abs/2203.05556 |
| 12 | TabPFN v2 (Nature) | Hollmann, Muller et al. | 2025 | Prior-fitted ICL transformer | Diverse member, and can learn from the small original dataset | Bagged 10k-row contexts; also a model fit on original data only, predicting train and test | M | M | https://github.com/priorlabs/tabpfn (DOI 10.1038/s41586-024-08328-6) |
| 13 | TabICL | Qu, Holzmuller, Varoquaux, Le Morvan | 2025 (ICML) | ICL that scales to about 500k rows | ICL member that fits this data size | TabICLClassifier OOF | M | M | https://arxiv.org/abs/2502.05564 |
| 14 | FT-Transformer ("Revisiting DL for tabular") | Gorishniy, Rubachev, Khrulkov, Babenko | 2021 (NeurIPS) | FT-Transformer and ResNet baselines | Attention-based diversity | FT-Transformer OOF | M | M | https://arxiv.org/abs/2106.11959 |
| 15 | TabR | Gorishniy et al. | 2024 (ICLR) | Retrieval-augmented MLP | Synthetic rows may have near-duplicates that retrieval exploits | kNN-target OOF feature or TabR | H | M | https://arxiv.org/abs/2307.14338 |
| 16 | TabArena | Erickson, Purucker et al. | 2025 (NeurIPS D&B) | Living benchmark | Evidence that tuned TabM/RealMLP and cross-family ensembles are state of the art | Choose stack members by TabArena rank | L | M | https://arxiv.org/abs/2506.16791 |
| 17 | Why tree-based models still outperform DL | Grinsztajn, Oyallon, Varoquaux | 2022 (NeurIPS D&B) | Explains NN weaknesses on tabular data | Sets expectations: NNs add diversity, not lift on their own | Feature selection before NNs | L | M | https://arxiv.org/abs/2207.08815 |
| 18 | CTGAN/TVAE | Xu, Skoularidou, Cuesta-Infante, Veeramachaneni | 2019 (NeurIPS) | Conditional GAN and VAE for tables | Playground data comes from deep generators, which leave artifacts | Probe value frequencies, decimals and impossible combinations; adversarial validation of train vs original | L | M | https://arxiv.org/abs/1907.00503 |
| 19 | Stacked generalization | Wolpert | 1992 | Stacking | Final-stage method | LR on OOF logits; small GBDT stacker | L | H | https://cafri-labs.github.io/lab-manual/papers/wolpert1992.pdf |
| 20 | Ensemble selection from libraries of models | Caruana, Niculescu-Mizil, Crew, Ksikes | 2004 (ICML) | Greedy hill climbing on the target metric (supports ROC area) | Hill-climb blend on OOF AUC | Forward selection with replacement, plus bagged selection | L | H | https://icml.cc/Conferences/2004/proceedings/abstracts/345.htm |
| 21 | AutoGluon-Tabular | Erickson et al. | 2020 | Multi-layer stacking with skip connections | Strong independent stack | best_quality run as a member or sanity check | L | M | https://arxiv.org/abs/2003.06505 |
| 22 | Distilling the Knowledge in a NN | Hinton, Vinyals, Dean | 2015 | Knowledge distillation | Used in the S6E3 (AUC) 1st place | Train a single model on soft stack targets | M | M | https://arxiv.org/abs/1503.02531 |
| 23 | Micci-Barreca target encoding | Micci-Barreca | 2001 (SIGKDD Expl.) | Smoothed target encoding | TE of categorical combos and binned numerics | Nested in-fold TE | L | M | https://cir.nii.ac.jp/crid/1360016867938549760 |
| 24 | Calibrating probability with undersampling | Dal Pozzolo, Caelen, Johnson, Bontempi | 2015 (IEEE SSCI) | Undersampling keeps ranking and changes calibration | AUC is unaffected, so negatives can be undersampled to speed up LM/NN training | Bag 5 to 10 undersampled models | L | M | https://ieeexplore.ieee.org/document/7376606 |
| 25 | DeLong test | DeLong, DeLong, Clarke-Pearson | 1988 (Biometrics) | Paired AUC comparison | Tells whether a +0.0003 OOF gain is real | Fast DeLong on OOF for every accepted change | L | M | https://scholars.duke.edu/publication/712661 |
| 26 | AUC optimization vs error-rate minimization | Cortes, Mohri | 2003 (NIPS) | Minimizing error does not maximize AUC | Motivates ranking objectives | XGBoost `rank:pairwise` as a diverse member | L | L | https://proceedings.neurips.cc/paper/2003/file/6ef80bb237adf4b6f77d0700e1255907-Paper.pdf |
| 27 | Deep AUC Maximization (LibAUC) | Yuan, Yan, Sonka, Yang | 2021 (ICCV) | AUC-margin loss | NN members can optimize AUC directly | AUCM loss on TabM/MLP | M | L | https://arxiv.org/abs/2012.03173 |
| 28 | Leakage in data mining | Kaufman, Rosset, Perlich | 2011 (KDD) | Leakage taxonomy | TE, original lookups and LM features all risk fold leakage | Audit every target-derived feature | L | M | https://dblp.org/rec/conf/kdd/KaufmanRP11.html |
| 29 | Over-fitting in model selection | Cawley, Talbot | 2010 (JMLR) | Selection bias from CV | Hundreds of experiments overfit the CV | Repeated CV across seeds for close calls | L | M | https://www.jmlr.org/papers/v11/cawley10a.html |
| 30 | Accounting for variance in ML benchmarks | Bouthillier et al. | 2021 (MLSys) | Randomize seeds and splits | Robust decisions | 3 seeds x 5 folds before accepting a change | L | M | https://arxiv.org/abs/2103.03098 |
| 31 | Failing Loudly | Rabanser, Gunnemann, Lipton | 2019 (NeurIPS) | Classifier two-sample tests | Shift detection between train, test and original | Adversarial validation plus per-feature KS | L | L | https://arxiv.org/abs/1810.11953 |
| 32 | Predicting good probabilities | Niculescu-Mizil, Caruana | 2005 (ICML) | Calibration of boosted trees | Matters for probability-averaged blends | Blend on ranks or logits, not raw probabilities | L | L | https://mlanthology.org/icml/2005/niculescumizil2005icml-predicting |
| 33 | Fawcett, Intro to ROC analysis | Fawcett | 2006 (PRL) | AUC equals a ranking probability | Justifies rank averaging | n/a | L | L | https://www2.cs.uh.edu/~acl/cs6397/Doc/2006-PRL-An%20Intro%20to%20ROC%20analysis.pdf |
| 34 | Focal loss | Lin, Goyal, Girshick, He, Dollar | 2017 (ICCV) | Down-weights easy negatives | Diversity for NN/LM heads at 1.67% positives | gamma 1 to 2 vs BCE | L | L | https://arxiv.org/abs/1708.02002 |
| 35 | Pseudo-Label (Lee 2013; via review) | D.-H. Lee | 2013 | Self-training | 300k unlabeled test rows | In-fold soft pseudo-labels | M | L to M | https://seunghan96.github.io/ssl/SemiSL_paper2 |
| 36 | SHAP / TreeSHAP | Lundberg, Lee; Lundberg et al. | 2017 / 2020 | Shapley attributions and interactions | Find feature pairs worth engineering explicitly | SHAP interaction ranking, then combo features | L | L | https://arxiv.org/abs/1705.07874 ; https://arxiv.org/abs/1905.04610 |
| 37 | BAF / Turning the Tables | Jesus, Pombal et al. | 2022 (NeurIPS D&B) | Fraud tables generated from real data by generative models | Closest academic analog to how Playground data is made | Read for generator-artifact intuition | L | L | https://arxiv.org/abs/2211.13358 |
| 38 | TabDDPM | Kotelnikov, Baranchuk, Rubachev, Babenko | 2023 (ICML) | Diffusion synthesizer | Generator family; optional minority augmentation | Low priority | M | L | https://arxiv.org/abs/2209.15421 |
| 39 | Optuna | Akiba et al. | 2019 (KDD) | TPE plus pruning | HPO | Tune on 3 folds, confirm on 5 with a new seed | L | M | https://arxiv.org/abs/1907.10902 |
| 40 | LLMs on Tabular Data: survey | Fang et al. | 2024 (TMLR) | Taxonomy of serialization, fine-tuning and prompting | A map of the LM-feature design space | Choose LM-ladder variants | L | L | https://arxiv.org/abs/2402.17944 |

---

## 2. GitHub repositories

Stars were not fetched for any repository, so every count below is UNVERIFIED. "Ckpt" means pretrained checkpoints are available.

| Repo | Stars | Method | Code quality | License | Ckpt | Usefulness here | Experiment enabled |
|---|---|---|---|---|---|---|---|
| github.com/jamesaycheese/kaggle-credit-card-fraud | UNVERIFIED | S6E11 GBDT trio, original-data lookups, in-fold TE, rank blend | Small, readable | UNVERIFIED | No | **Very high**: competition-specific numbers (CV .9474 single model, LB .94843 blend) | Reproduce the baseline ladder and confirm the original-data lookup gain |
| github.com/dmlc/xgboost | UNVERIFIED | GBDT (GPU, native categoricals) | Production | Apache-2.0 | No | Core | GPU XGBoost with enable_categorical |
| github.com/microsoft/LightGBM | UNVERIFIED | GBDT | Production | MIT | No | Core | LGBM, DART, GOSS variants |
| github.com/catboost/catboost | about 7.8k (third-party, UNVERIFIED) | Ordered boosting | Production | Apache-2.0 | No | Core | GPU CatBoost with cat_features |
| github.com/yandex-research/tabm | UNVERIFIED | TabM | Research-grade, pip package | UNVERIFIED | No | High | TabM stack member |
| github.com/dholzmueller/pytabkit | UNVERIFIED | RealMLP plus tuned GBDT defaults | sklearn API | UNVERIFIED | No | High | Quick strong NN and GBDT baselines |
| github.com/yandex-research/rtdl-num-embeddings | UNVERIFIED | PLE and periodic embeddings | pip package | UNVERIFIED | No | Medium | Numeric embeddings for MLP/TabM |
| github.com/yandex-research/tabular-dl-revisiting-models | UNVERIFIED | FT-Transformer, ResNet | Research | UNVERIFIED | No | Medium | FT-Transformer member |
| github.com/yandex-research/tabular-dl-tabr | UNVERIFIED | TabR | Research | UNVERIFIED | No | Medium | Retrieval member |
| github.com/priorlabs/tabpfn | UNVERIFIED | TabPFN | Production | Prior Labs License (Apache-2.0 plus attribution) for v2; later weights non-commercial | Yes (HF) | Medium | Bagged-context TabPFN; model trained on original data |
| github.com/soda-inria/tabicl | UNVERIFIED | TabICL | pip package | UNVERIFIED | Yes (HF jingang/TabICL) | Medium | Large-context ICL member |
| github.com/layer6ai-labs/TabDPT | UNVERIFIED | TabDPT | Research | UNVERIFIED | Yes (UNVERIFIED) | Low to Medium | Alternative ICL |
| github.com/kathrinse/be_great | about 351 (search snippet, UNVERIFIED) | GReaT (DistilGPT-2 on serialized rows) | pip `be-great` | UNVERIFIED | Uses HF LMs | High for LM-feature work | Serialization code; class-conditional LM likelihood |
| github.com/UW-Madison-Lee-Lab/LanguageInterfacedFineTuning | UNVERIFIED | LIFT | Research | UNVERIFIED | No | Medium | Serialization and fine-tune recipes |
| github.com/jyansir/tp-berta | UNVERIFIED | TP-BERTa | Research | UNVERIFIED | Yes (UNVERIFIED) | Medium | Magnitude tokenization |
| github.com/pyg-team/pytorch-frame | about 698 (dated, UNVERIFIED) | Tabular DL with text_embedded columns | Production | MIT | No | Medium | Mix LM embeddings with tabular columns |
| github.com/pytorch-tabular/pytorch_tabular | UNVERIFIED | Tabular DL zoo | Production | MIT | No | Low | Quick DL baselines |
| github.com/qile2000/LAMDA-TALENT | UNVERIFIED | 30+ tabular methods, ModernNCA | Research toolbox | UNVERIFIED | No | Medium | Run many DL baselines on shared folds |
| github.com/autogluon/tabarena | UNVERIFIED | Benchmark | Research | UNVERIFIED | No | Low | Model selection evidence |
| github.com/naszilla/tabzilla | UNVERIFIED | Benchmark | Research | UNVERIFIED | No | Low | n/a |
| github.com/sdv-dev/SDV, github.com/sdv-dev/CTGAN | UNVERIFIED | Tabular generators | Production | Business Source License (SDV) | No | Medium | Learn generator artifacts by training CTGAN on the original data |
| github.com/yandex-research/tab-ddpm | UNVERIFIED | Diffusion synthesizer | Research | MIT | No | Low | Minority augmentation (low priority) |
| github.com/amazon-science/tabsyn | UNVERIFIED | Latent diffusion synthesizer | Research | UNVERIFIED | No | Low | n/a |
| github.com/vanderschaarlab/synthcity | UNVERIFIED | Generators plus detection metrics | Production | UNVERIFIED | No | Low | Real-vs-synthetic detection |
| github.com/Optimization-AI/LibAUC | UNVERIFIED | AUC losses | Library | UNVERIFIED | No | Low to Medium | AUCM loss for NN members |
| github.com/scikit-learn-contrib/imbalanced-learn | UNVERIFIED | Resampling | Production | MIT | No | Low | Undersampling bags |
| github.com/optuna/optuna-integration | UNVERIFIED | LightGBMTunerCV | Production | MIT | No | Low | Stepwise LGBM tuning |
| github.com/slundberg/shap; github.com/ramitchell/gputreeshap | UNVERIFIED | SHAP / GPU TreeSHAP | Production | UNVERIFIED | No | Low | Interaction discovery |
| github.com/microsoft/LoRA | UNVERIFIED | LoRA | Reference | UNVERIFIED | No | Low to Medium | LoRA on larger LMs |
| github.com/feedzai/bank-account-fraud | UNVERIFIED | BAF dataset and notebooks | Good | UNVERIFIED | No | Low | Background |
| github.com/amazon-science/fraud-dataset-benchmark | about 250 (aggregator, UNVERIFIED) | Fraud benchmark loaders | Good | UNVERIFIED | No | Low | Background |
| github.com/Fraud-Detection-Handbook/fraud-detection-handbook | UNVERIFIED | Fraud ML handbook | Good (Jupyter Book) | UNVERIFIED | No | Medium | Fraud feature ideas |

---

## 3. Pretrained models

**Rule risk.** Playground competitions usually allow publicly available pretrained models, but this competition's Rules tab has not been read here. Confirm the rules on external models and data, and on licenses such as the non-commercial TabPFN-2.5 and later weights, before relying on any of these.

| Model | Architecture | Training data | License | Size | Compute (this task) | Transferability | Rule risk | Experiment |
|---|---|---|---|---|---|---|---|---|
| openai-community/gpt2 | Decoder transformer, byte-level BPE | WebText | MIT | 124M | 1M rows of about 80 to 150 tokens; one epoch per fold is several GPU-hours on a T4/P100 class card (estimate) | Weak prior for numbers, but learns serialized-row patterns once fine-tuned | Low | Fine-tune 5-fold for classification, use the OOF logit as a stack feature, and also try frozen mean-pooled embeddings |
| distilbert/distilgpt2 | 6-layer distilled GPT-2 | OpenWebText | Apache-2.0 | 82M | About 2x faster than GPT-2 | Same as GPT-2; GReaT's default | Low | Cheapest rung of the LM ladder; class-conditional likelihood features |
| Qwen/Qwen2.5-0.5B | Decoder LM | UNVERIFIED (general web) | Apache-2.0 | about 494M | LoRA needed; about 4x GPT-2 cost (estimate) | Digit-level tokenization handles numbers better | Low | Upper rung of the LM ladder via LoRA |
| answerdotai/ModernBERT-base | Encoder, alternating local/global attention | 2T tokens | Apache-2.0 | 149M | Comparable to GPT-2 | Encoders suit sequence classification | Low | Encoder rung; compare with GPT-2 |
| distilbert/distilbert-base-cased | Distilled BERT encoder | Wikipedia + BookCorpus | Apache-2.0 | 66M | Low | Moderate | Low | Cheap encoder rung |
| all-MiniLM-L6-v2 (sentence-transformers) | MiniLM sentence encoder | about 1.17B sentence pairs | Apache-2.0 | 384-dim output (parameter count UNVERIFIED) | Very low | Frozen embeddings only | Low | Embedding, then PCA, then GBDT (likely low gain) |
| Prior-Labs/TabPFN-v2-clf | Prior-fitted ICL transformer | Synthetic priors | Prior Labs License (Apache-2.0 plus attribution) | UNVERIFIED | Context limited to about 10k rows, so bagging is needed | High for tabular data | Low to Medium | Bagged subsample contexts; model fit only on the original dataset |
| Prior-Labs/tabpfn_2_5 | TabPFN-2.5 | Synthetic priors | TABPFN-2.5 License (non-commercial, gated) | UNVERIFIED | Larger contexts | High | **Medium to High** (non-commercial license) | Use only if the rules permit |
| jingang/TabICL (TabICL-clf) | Column-then-row attention plus ICL | Synthetic tables up to 60k rows | UNVERIFIED | Checkpoint about 100MB (older README) | Handles about 500k rows | High | Low to Medium | Large-context ICL member |

---

## 4. Related public datasets

| Dataset | Task | Size | Labels | License | Similarity to S6E11 | Use | Classification |
|---|---|---|---|---|---|---|---|
| **Credit Card Fraud Detection 2026 (uditjain13)**, https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026 | Binary fraud | about 20k rows (snippet) | is_fraud, about 1.7% | UNVERIFIED | **Source dataset** per a public S6E11 README | Original-value lookup features (a reported CV gain); optionally append rows; adversarial validation of original vs train | **Competition-uncertain**: Playground rules usually allow the original data, but check this competition's rules and the dataset license |
| ULB Credit Card Fraud (mlg-ulb), mirror https://baselight.app/u/kaggle/dataset/mlg_ulb_creditcardfraud | Binary fraud | 284,807 rows | Class, 0.172% | UNVERIFIED | Low (PCA features) | Background only | Research-only |
| IEEE-CIS Fraud Detection, https://www.kaggle.com/c/ieee-fraud-detection/data | Binary fraud | 590,540 rows | isFraud, 3.5% | Competition rules | Low | Background | Research-only / Not recommended |
| PaySim (ealaxi/paysim1), mirror https://baselight.app/u/kaggle/dataset/ealaxi_paysim1 | Mobile money fraud | 6.36M rows | 0.13% | UNVERIFIED | Low | n/a | Not recommended |
| Sparkov (kartik2112/fraud-detection), mirror https://baselight.app/u/kaggle/dataset/kartik2112_fraud_detection | Card fraud (simulated) | 1000 customers x 800 merchants | about 5.7% | UNVERIFIED | Low (merchant category concept only) | n/a | Not recommended |
| Bank Account Fraud suite, https://github.com/feedzai/bank-account-fraud | Account-opening fraud | Large (UNVERIFIED) | Imbalanced | UNVERIFIED | Conceptual (generator-made from real data) | Generator-artifact research | Research-only |
| Credit Card Fraud Detection Dataset 2026 (mohankrishnathalla) | Card fraud (synthetic) | 100k rows, 43 features | UNVERIFIED | UNVERIFIED | Low (different schema) | n/a | Not recommended |
| Synthetic Credit Card Transactions (praneeth1265) | Card fraud (synthetic) | 500k rows | 13.1% | UNVERIFIED | Low | n/a | Not recommended |
| Fraud Dataset Benchmark, https://www.github.com/amazon-science/fraud-dataset-benchmark | 9 fraud datasets | Varies | Varies | UNVERIFIED | Low | Background | Research-only |

---

## 5. Related previous competitions and winning solutions

Only write-ups whose links were seen are listed. **Not verified**: winning write-ups for S3E4 (tabular credit card fraud), S4E1, S4E7, S4E10, S5E7 and S5E8. Kaggle discussion pages are not indexed by search, so those links are absent rather than guessed.

| Competition | Metric | Write-up (verified link) | Transferable ideas |
|---|---|---|---|
| Playground S6E3: telecom churn (Mar 2026) | AUC | NVIDIA blog, 1st place: https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/ | 850 experiments leading to a 4-level stack of 150 models; hill climbing, plus Ridge/LR, NN and GBDT stackers; distillation from OOF and test predictions; save OOF and test predictions for every run |
| Playground S6E2: heart disease (Feb 2026) | AUC (evaluated by the author via OOF AUC; official metric UNVERIFIED) | 1st place: https://www.kaggle.com/competitions/playground-series-s6e2/writeups/1st-place-solution-diversity-selection-and-t ; 2nd place: https://www.kaggle.com/competitions/playground-series-s6e2/writeups/2nd-place-solution-avoid-leaks-and-overfitting | Diversity (GBDT, CatBoost, RealMLP); digit, binning and frequency features; linear blender over a selected subset; trust CV; avoid TE leakage. Synthetic label-flip ceiling (discussion 673079) |
| Playground Apr 2025: podcast listening time | RMSE | https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-a-kaggle-competition-with-stacking-using-cuml/ | 75 diverse L1 models selected from 500; GPU stacking |
| Playground Feb 2025: backpack price | RMSE | https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-kaggle-competition-with-feature-engineering-using-nvidia-cudf-pandas | Mass groupby-aggregation features (more than 10k candidates) on GPU |
| Several Playground 1st places (Backpack, Insurance, Calorie, Podcast, Fertilizer, Rainfall 2nd) | Various | Playbook: https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data | Pairwise categorical combos, hill climbing, stacking, soft pseudo-labels, seed bagging and 100% refit |
| IEEE-CIS Fraud Detection (2019) | AUC | NVIDIA overview: https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution ; 1st-place summary (Korean): https://eda-ai-lab.tistory.com/448 | Feature engineering beats tuning; adversarial validation; UID aggregation (only weakly applicable to i.i.d. synthetic rows) |
| Porto Seguro Safe Driver (2017) | Normalized Gini (equals 2·AUC−1) | Via Kaggle Workbook: https://packtpub.com/en-at/product/the-kaggle-workbook-9781804611210 | Swap-noise DAE on train+test giving NN features; equal-weight blend of LGBM and 5 NNs |
| Home Credit Default Risk (2018) | AUC | 2nd place slides: https://speakerdeck.com/hoxomaxwell/home-credit-default-risk-2nd-place-solutions ; 5th place: https://deepsense.ai/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/ | Heavy feature engineering plus GBDT ensembles for credit AUC |
| AMEX Default Prediction (2022) | Gini@4% composite | NVIDIA: https://developer.nvidia.com/blog/predicting-credit-defaults-using-time-series-models-with-recursive-neural-networks-and-xgboost/ | GBDT + NN; knowledge distillation of LightGBM into a Transformer (15th place, Deotte) |

---

## 6. Suggested experiment queue

Ordered by expected value per hour.

1. Shared 5-fold stratified folds, keeping OOF and test predictions for every model.
2. GBDT trio with original-dataset lookup features and in-fold TE. Target: reproduce about .947 CV.
3. Generator-artifact features: digits and decimals of numerics, value counts across train+test+original, and adversarial validation.
4. Diversity members: TabM/RealMLP with PLE, CatBoost with all categoricals, TabICL, and bagged TabPFN.
5. LM ladder: frozen GPT-2 embeddings into GBDT, then DistilGPT-2 and GPT-2 fine-tuned 5-fold, then a ModernBERT or Qwen-0.5B LoRA if gains continue. Use undersampled negatives for speed (AUC is preserved).
6. Level-2: rank average, then hill climbing with replacement, then LR on logits and a small GBDT stacker. Accept changes only with DeLong p<0.05 or consistent gains across 3 seeds.
7. Distillation and pseudo-labeling: refit on the stack's soft targets plus soft-labeled test rows (in-fold), with seed bagging and a 100% refit.
