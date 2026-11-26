import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import parse_float, GOAL

WARMUP = 20
REFIT = 10
QUANTILE = 0.30  # slightly generous, since forest predictions are shrunk toward the mean


def row_features(r, feat_idx):
    out = []
    for j in feat_idx:
        v = parse_float(r[j]) if j < len(r) else None
        out.append(-999.0 if v is None else v)
    return out


def stream(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]

    seenX, seenY = [], []
    model = None
    last_fit = 0
    flagged = []
    for i, r in enumerate(rows):
        x = row_features(r, feat_idx)
        if len(seenY) >= WARMUP:
            if model is None or len(seenY) - last_fit >= REFIT:
                model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
                model.fit(np.array(seenX), np.array(seenY))
                last_fit = len(seenY)
            thr = float(np.quantile(seenY, QUANTILE))
            pred = float(model.predict(np.array([x]))[0])
            if pred <= thr:
                flagged.append(i)
        # goal is revealed after the decision
        y = parse_float(r[gi]) if len(r) > gi else None
        if y is not None:
            seenX.append(x)
            seenY.append(y)
    return flagged, len(rows)


def main():
    flagged, n = stream(sys.argv[1])
    print(f"Processed {n} configs in arrival order; flagged {len(flagged)} as likely cheap "
          f"(predicted to be in the lowest-bill quarter).")
    print(f"The first {WARMUP} configs with a known bill are used only for learning.")
    if flagged:
        print("Flagged rows: " + ", ".join(str(i) for i in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
