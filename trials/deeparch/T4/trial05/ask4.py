import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL, build

WARMUP = 8
REFIT_EVERY = 5


def parse_subset(args):
    if not args:
        return None
    s = set()
    for a in args:
        for tok in a.replace(",", " ").split():
            try:
                s.add(int(tok))
            except ValueError:
                pass
    return s


def flag_stream(header, rows, subset=None):
    gi, feat_idx = build(header, rows)
    seen_X, seen_y = [], []
    flagged = []
    model = None
    med = None
    since_fit = 0
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        x = [to_float(r[k]) if k < len(r) else None for k in feat_idx]
        xv = np.array([np.nan if v is None else v for v in x], dtype=float)
        # decide before seeing the goal
        if len(seen_y) >= WARMUP:
            if model is None or since_fit >= REFIT_EVERY:
                try:
                    from sklearn.ensemble import RandomForestRegressor
                    X = np.array(seen_X, dtype=float)
                    med = np.nanmedian(X, axis=0)
                    med = np.where(np.isnan(med), 0.0, med)
                    X = np.where(np.isnan(X), med, X)
                    model = RandomForestRegressor(n_estimators=150, random_state=0,
                                                  min_samples_leaf=2, n_jobs=1)
                    model.fit(X, np.array(seen_y, dtype=float))
                    since_fit = 0
                except Exception:
                    model = None
            if model is not None:
                t = np.where(np.isnan(xv), med, xv).reshape(1, -1)
                p = float(model.predict(t)[0])
                thr = float(np.quantile(seen_y, 0.25))
                if p <= thr:
                    flagged.append(i)
        # now the goal is revealed
        y = to_float(r[gi]) if gi < len(r) else None
        if y is not None:
            seen_X.append(xv)
            seen_y.append(y)
            since_fit += 1
    return flagged


def main():
    path = sys.argv[1]
    subset = parse_subset(sys.argv[2:])
    header, rows = load(path)
    flagged = flag_stream(header, rows, subset)
    print(f"Flagged {len(flagged)} config(s) as likely cheap (predicted in best quarter "
          f"of bills seen so far; first {WARMUP} labeled rows used only for warm-up):")
    print(", ".join(str(i) for i in flagged) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
