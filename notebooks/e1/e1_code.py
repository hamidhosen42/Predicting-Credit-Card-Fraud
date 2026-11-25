# E1 (public 0.95544): goodpjw2008 board step O + 0.30 x the part of our PM8r8b file orthogonal to the scored step directions,
# then the four zero-fraud zones sent to the bottom. Whole-file arithmetic in logit ranks; no labels are used.
import os, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

INPUT = Path(os.environ.get('S6_INPUT', '/kaggle/input')); OUT = Path(os.environ.get('S6_OUTPUT', '/kaggle/working'))
SHA = {'goodpjw_step_j.csv': 'ce1ce629bf10004712d96f68c9998867728b2130122ac0f46f76be470e4fca5f',   # public 0.95508
       'goodpjw_step_k.csv': '83c793227c6d72169f866d5042fdcffe378c087f6f7a949241712e534856c9ec',   # 0.95519
       'goodpjw_step_l.csv': 'c3593749b2afa884e2071f6ad6e4e4df2ad9eb1ec6f8e764cc3bf1ac9d20b96a',   # 0.95527
       'goodpjw_step_m.csv': 'bed323097b1d78a8d0ef55dcaccae7cccae9b5a6f12ba3f6a696b994dcc0432a',   # 0.95531
       'goodpjw_step_n.csv': '4809c90b7df73471d08e0ac7576a04427d76e2663edae82dc70db690259f5c7c',   # 0.95533
       'goodpjw_step_o_0p95536.csv': 'd73c42075ddde3c0f0746482cc42f955cfde9d25d2ec7f6771fc1c43fd5fd2f9',
       'hosen_PM8r8b_0p95510.csv': 'c1f54584ff79e377c10ce96d5822657be1cc6205c2d2d620a5dd600878e229a9'}

def find(name, digest=None):
    hits = [p for p in sorted(INPUT.rglob(name)) if digest is None or hashlib.sha256(p.read_bytes()).hexdigest() == digest]
    assert len(hits) >= 1, f'{name} not found (or checksum differs)'
    return hits[0]

L = lambda v: logit((rankdata(v) - 0.5) / len(v))
U = lambda v: (rankdata(v) - 0.5) / len(v)
sample = pd.read_csv(find('sample_submission.csv')); ids = sample['id'].to_numpy()
def get(name):
    d = pd.read_csv(find(name, SHA[name]))
    return L(d.set_index('id').loc[ids, 'is_fraud'].to_numpy(np.float64))

J, K, Lf, M, N = (get(f'goodpjw_step_{s}.csv') for s in 'jklmn')
O = get('goodpjw_step_o_0p95536.csv'); P8 = get('hosen_PM8r8b_0p95510.csv')

# Zero-fraud zones (daoviet, goodpjw2008, Weni Mohamed): 0 frauds in 39,149 training rows
te = pd.read_csv(find('test.csv')).set_index('id').loc[ids]
b = lambda c: te[c].astype(str).isin(['True', '1', '1.0']).to_numpy()
v, m = te['velocity_score'].to_numpy(), te['merchant_risk_score'].to_numpy()
clean = ((te['cvv_retry_count'].to_numpy() == 0) & (te['prior_disputes'].to_numpy() == 0) & ~b('is_new_merchant')
         & ~b('is_foreign_transaction') & ~b('used_vpn') & ~b('ip_country_mismatch') & ~b('billing_shipping_mismatch')
         & ~b('is_ai_generated_scam_attempt'))
ZONES = (m < 13.1) | ((v <= 4.1) & (m <= 20.0)) | (clean & (((v <= 4.1) & (m <= 33.8)) | ((v <= 6.0) & (m <= 25.0))))
print(f'test rows in zones 1-4: {ZONES.sum():,}')
Zr = lambda x: U(U(x) - 2 * ZONES)

# Blending O towards PM8r8b partly undoes goodpjw's steps (cosine about -0.3), so keep only the part of PM8r8b - O
# orthogonal to the scored step directions J->K->L->M->N->O.
B = np.column_stack([K - J, Lf - K, M - Lf, N - M, O - N])
dP = P8 - O
R = dP - B @ np.linalg.lstsq(B, dP, rcond=None)[0]
print(f'share of |PM8r8b - O| kept after removing the step directions: {np.linalg.norm(R) / np.linalg.norm(dP):.4f}')
E1 = Zr(O + 0.30 * R)
print(f'rank correlation with step O: {np.corrcoef(E1, U(O))[0, 1]:.6f}')

OUT.mkdir(parents=True, exist_ok=True)
sample.assign(is_fraud=E1).to_csv(OUT / 'submission.csv', index=False)
print('SHA256', hashlib.sha256((OUT / 'submission.csv').read_bytes()).hexdigest())
