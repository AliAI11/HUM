import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def hum_dir() -> Path:
    env = os.environ.get("HUM_DIR")
    if env:
        return Path(env)
    return Path("/content/drive/MyDrive/HUM")


# core metrics, mirroring official evaluate.py (average-tie ranks, tau-b, 0.0 on zero variance)
def srcc(y, p):
    return float(stats.pearsonr(stats.rankdata(y), stats.rankdata(p))[0]) \
        if np.std(stats.rankdata(y)) > 0 and np.std(stats.rankdata(p)) > 0 else 0.0


def lcc(y, p):
    if np.std(y) == 0 or np.std(p) == 0:
        return 0.0
    return float(np.corrcoef(y, p)[0, 1])


def ktau(y, p):
    v = stats.kendalltau(y, p, variant="b")[0]
    return 0.0 if np.isnan(v) else float(v)


def mse(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


METRICS = {"SRCC": srcc, "LCC": lcc, "KTAU": ktau, "MSE": mse}


def all_metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return {k: f(y, p) for k, f in METRICS.items()}


def load_truth(split, root=None):
    root = root or hum_dir()
    df = pd.read_csv(root / "embeddings" / f"{split}_index.csv")
    gen_cols = ([c for c in df.columns if c.lower() == "model_id"]
                or [c for c in df.columns if "gen" in c.lower()]
                or [c for c in df.columns if "model" in c.lower()])
    if not gen_cols:
        raise ValueError(f"No generator column in {split}_index.csv: {list(df.columns)}")
    df = df.rename(columns={gen_cols[0]: "generator"})
    return df[["wav_file_name", "text", "average_score", "generator"]]


def _merge(pred_csv, split, root=None):
    truth = load_truth(split, root)
    pred = pd.read_csv(pred_csv)
    missing = {"wav_file_name", "pred_score"} - set(pred.columns)
    if missing:
        raise ValueError(f"{pred_csv} is missing columns {missing}")
    df = truth.merge(pred[["wav_file_name", "pred_score"]], on="wav_file_name", how="inner")
    df["pred_score"] = pd.to_numeric(df["pred_score"], errors="coerce")
    df = df.dropna(subset=["pred_score", "average_score"]).reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("Fewer than 2 valid pairs")
    if len(df) != len(truth):
        print(f"WARNING {pred_csv}: scored {len(df)} of {len(truth)} clips", file=sys.stderr)
    return df


def score_file(pred_csv, split=None, n_boot=1000, seed=0, root=None):
    """Metrics + 95% CI (bootstrap over SENTENCES, not clips) + SRCC per generator."""
    pred_csv = Path(pred_csv)
    if split is None:
        split = pred_csv.stem
    df = _merge(pred_csv, split, root)
    y, p = df["average_score"].to_numpy(float), df["pred_score"].to_numpy(float)
    out = {"n": len(df), "metrics": all_metrics(y, p)}

    sent_ids = pd.factorize(df["text"].str.strip().str.lower())[0]
    groups = [np.flatnonzero(sent_ids == s) for s in range(sent_ids.max() + 1)]
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in METRICS}
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        for k, v in all_metrics(y[idx], p[idx]).items():
            boots[k].append(v)
    out["ci"] = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                 for k, v in boots.items()}
    out["srcc_per_generator"] = {
        str(g): srcc(sub["average_score"].to_numpy(float), sub["pred_score"].to_numpy(float))
        for g, sub in df.groupby("generator") if len(sub) >= 2
    }
    return out


def format_result(r):
    m, ci = r["metrics"], r["ci"]
    lines = [f"n = {r['n']}"]
    for k in METRICS:
        lines.append(f"{k:5s} {m[k]:.4f}   95% CI [{ci[k][0]:.4f}, {ci[k][1]:.4f}]")
    lines.append("SRCC per generator:")
    for g, v in r["srcc_per_generator"].items():
        lines.append(f"  {g}: {v:.4f}")
    return "\n".join(lines)


EXPECTED_VAL = {"SRCC": 0.5844, "LCC": 0.5995, "KTAU": 0.4186, "MSE": 3.6368}


def check(root=None):
    root = root or hum_dir()
    r = score_file(root / "predictions" / "official_model" / "validation.csv", "validation", root=root)
    print(format_result(r))
    ok = True
    for k, want in EXPECTED_VAL.items():
        got = round(r["metrics"][k], 4)
        ok &= got == want
        print(f"[{'OK ' if got == want else 'BAD'}] {k}: got {got}  expected {want}")
    print("PASS" if ok else "FAIL")
    return ok
