"""Submit a file to playground-series-s6e11, wait for the public score, log it.
Usage: python3 tools/submit.py <csv_path> <exp_id> <cv_auc> "<note>"
       python3 tools/submit.py --refresh      (re-sync scores of all logged submissions)
Log: submissions/submissions.csv
"""
import sys, os, subprocess, time, csv, io, datetime
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMP = "playground-series-s6e11"
LOG = os.path.join(ROOT, "submissions", "submissions.csv")
COLS = ["submitted_utc", "kaggle_ref", "exp_id", "file", "cv_auc", "public_lb", "status", "description", "note"]


def kg(*args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env["KAGGLE_API_TOKEN"] = open(os.path.join(ROOT, "token.txt")).read().strip()
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True, env=env, encoding="utf-8")
    return r.stdout + r.stderr


def remote():
    out = kg("competitions", "submissions", COMP, "--csv", "--page-size", "100")
    return pd.read_csv(io.StringIO(out[out.index("ref,"):]))


def validate(path):
    s = pd.read_csv(path)
    ss = pd.read_csv(os.path.join(ROOT, "data", "sample_submission.csv"))
    assert list(s.columns) == ["id", "is_fraud"], s.columns
    assert len(s) == len(ss) and (s.id.values == ss.id.values).all(), "id mismatch"
    assert np.isfinite(s.is_fraud).all(), "NaN/inf"
    assert s.is_fraud.nunique() > 1000, "too few unique values"


def load_log():
    return pd.read_csv(LOG, dtype=str) if os.path.exists(LOG) else pd.DataFrame(columns=COLS)


def save_log(df):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    df[COLS].to_csv(LOG, index=False)


def refresh():
    df = load_log(); r = remote()
    for i, row in df.iterrows():
        m = r[r["ref"].astype(str) == str(row["kaggle_ref"])]
        if len(m):
            df.loc[i, "public_lb"] = str(m.iloc[0]["publicScore"]); df.loc[i, "status"] = str(m.iloc[0]["status"])
    save_log(df); print(df[["submitted_utc", "exp_id", "cv_auc", "public_lb", "status"]].to_string())


if __name__ == "__main__":
    if sys.argv[1] == "--refresh":
        refresh(); sys.exit()
    path, exp_id, cv, note = sys.argv[1], sys.argv[2], sys.argv[3], (sys.argv[4] if len(sys.argv) > 4 else "")
    validate(path)
    before = set(remote()["ref"].astype(str))
    desc = f"{exp_id} | CV {cv} | {note}"[:200]
    print(kg("competitions", "submit", COMP, "-f", path, "-m", desc).encode("ascii", "replace").decode()[-300:])
    ref, score, status = "", "", "PENDING"
    for _ in range(60):
        time.sleep(10)
        r = remote(); new = r[~r["ref"].astype(str).isin(before)]
        if len(new):
            row = new.iloc[0]; ref, status = str(row["ref"]), str(row["status"])
            score = "" if pd.isna(row["publicScore"]) else str(row["publicScore"])
            if "COMPLETE" in status or "ERROR" in status:
                break
    df = load_log()
    df = pd.concat([df, pd.DataFrame([dict(submitted_utc=datetime.datetime.utcnow().isoformat(timespec="seconds"),
                                           kaggle_ref=ref, exp_id=exp_id, file=os.path.relpath(path, ROOT), cv_auc=cv,
                                           public_lb=score, status=status, description=desc, note=note)])])
    save_log(df)
    print(f"LOGGED: {exp_id} CV={cv} PUBLIC={score} status={status}")
