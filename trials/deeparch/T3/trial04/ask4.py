import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor

WARMUP = 12
REFIT_EVERY = 4


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def roles(header):
    goal = None
    feats = []
    for i, name in enumerate(header):
        if name.endswith("X"):
            continue
        if name.endswith("-") or name.endswith("+"):
            if goal is None:
                goal = i
            continue
        feats.append(i)
    return feats, goal


class Encoder:
    """Incremental encoding: numeric if parseable, else order-of-arrival codes."""

    def __init__(self):
        self.maps = {}

    def enc(self, col, v):
        v = v.strip()
        if v == "?" or v == "":
            return np.nan
        try:
            return float(v)
        except ValueError:
            m = self.maps.setdefault(col, {})
            if v not in m:
                m[v] = len(m)
            return float(m[v])


def parse_goal(v):
    try:
        return float(v)
    except ValueError:
        return None


def run(path):
    header, rows = load(path)
    feats, goal = roles(header)
    encoder = Encoder()
    X_seen, y_seen = [], []
    flagged = []
    model = None
    since_fit = 0
    preds = {}
    for idx, r in enumerate(rows):
        x = [encoder.enc(c, r[c] if c < len(r) else "?") for c in feats]
        flag = False
        if len(y_seen) >= WARMUP:
            if model is None or since_fit >= REFIT_EVERY:
                Xa = np.array(X_seen, dtype=float)
                Xa = np.nan_to_num(Xa, nan=-1.0)
                model = RandomForestRegressor(
                    n_estimators=100, min_samples_leaf=2, random_state=0, n_jobs=-1
                )
                model.fit(Xa, np.array(y_seen))
                since_fit = 0
            xa = np.nan_to_num(np.array([x], dtype=float), nan=-1.0)
            p = float(model.predict(xa)[0])
            thr = float(np.quantile(y_seen, 0.25))
            preds[idx] = p
            if p <= thr:
                flag = True
                flagged.append(idx)
        # goal revealed after decision
        g = parse_goal(r[goal]) if goal is not None and goal < len(r) else None
        if g is not None:
            X_seen.append(x)
            y_seen.append(g)
            since_fit += 1
    return rows, flagged, preds, goal


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    rows, flagged, preds, goal = run(sys.argv[1])
    print(f"Processed {len(rows)} rows in arrival order; flagged {len(flagged)} "
          f"as likely to be in the cheapest quarter (lowest training bill).")
    print(f"First {WARMUP} rows were used for warm-up and not flagged.")
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            try:
                i = int(a)
            except ValueError:
                continue
            if i in preds:
                print(f"row {i}: predicted bill {preds[i]:.4f}, flagged={i in flagged}")
            else:
                print(f"row {i}: no prediction (warm-up or out of range)")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
