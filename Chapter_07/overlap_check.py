# overlap_check.py
import pandas as pd
from sklearn.linear_model import LogisticRegression

def check_overlap(df: pd.DataFrame, treatment: str,
                  adjust: list[str], lo=0.1, hi=0.9) -> dict:
    X, t = df[adjust].to_numpy(), df[treatment].to_numpy()
    e = LogisticRegression(max_iter=1000).fit(X, t) \
            .predict_proba(X)[:, 1]          # propensity e(z)
    outside = (e < lo) | (e > hi)
    return {"e_min": float(e.min()), "e_max": float(e.max()),
            "share_outside": float(outside.mean()),
            "ok": bool(outside.mean() < 0.05),
            "keep_mask": ~outside}           # common support

report = check_overlap(df, "tutoring", ["prior_gpa"])
