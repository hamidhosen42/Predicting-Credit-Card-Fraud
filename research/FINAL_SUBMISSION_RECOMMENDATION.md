# S6E11 — Final Submission Recommendation (2026-11-24)

Deadline: 2026-11-30 23:59 UTC. Final দুটো Kaggle-এ **নিজে হাতে select করতে হবে**। না করলে Kaggle নিজে থেকে বেছে নেয়, আর সেটা ভুল file হতে পারে।

## সুপারিশ

| Pick | File | OOF (fold-mean) | Public | কেন |
|---|---|---|---|---|
| 1 (honest) | `F14N_restack_nov23` | 0.952682 | 0.95309 | সবচেয়ে ভালো nested CV, যা public-এও টিকেছে (F13Z 0.95294-এর চেয়ে উপরে) |
| 2 (hedge) | `PMCV3Z_zones` | CV ≥ E01 (5/5) | 0.95395 | public-এ বেশি, অথচ CV-তে কোনো ক্ষতি নেই |

Public-best ladder file-গুলো (K3/M1, 0.95568) বাছাইয়ে রাখা হয়নি। ওগুলো goodpjw step momentum, যা public 20%-এ tune করা, আর CV-তে বেশিরভাগ হারায়। Private 80%-এ এগুলো টিকবে, এমন কোনো প্রমাণ নেই।

## যা বাদ গেছে, এবং কেন

- **F15Pc / F15P (pairwise stack):**
  - OOF-এ +33 pts (5/5), কিন্তু public-এ −59 / −80।
  - কারণ: বড় weight পড়েছে single-seed বনাম bag জোড়ায়, অর্থাৎ seed-noise-এর পার্থক্যে। Test-এ এই পার্থক্য ছোট হয়ে যায়।
  - Cluster-গড় নেওয়া version (F15Pb): OOF +7, public −13।
- **E08 (top অঞ্চলে local re-rank), E09 (family বাদ দেওয়া):** কোনোটাই +1 pt-এর keep-bar পার হয়নি।

## পরের experiment-এর জন্য নিয়ম

কোনো stack-এর লাভ তখনই গোনা হবে, যখন cluster-গড় নেওয়া member দিয়েও (corr distance 0.005) সেই লাভ টিকে থাকে।
