import csv
import json
import math
import sys

FEATS = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
         "ATFD_method", "FDP_method", "LAA_method", "FANOUT_method",
         "CFNAMM_method", "CINT_method", "NOAV_method", "CM_method",
         "CC_method", "NOP_method", "CLNAMM_method"]
GOALS = ["Is_LM+", "Is_FE+"]
K = 7
WINDOW = 1500
WARMUP = 8


def num(v):
    v = (v or "").strip()
    if v == "?" or v == "":
        return None
    low = v.lower()
    if low == "true":
        return 1.0
    if low == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def vec(row, cols):
    out = []
    for c in cols:
        x = num(row.get(c))
        if x is None or x < 0:
            x = 0.0
        out.append(math.log1p(x))
    return out


def predict(x, hist):
    if not hist:
        return 0.0
    ds = []
    for v, g in hist[-WINDOW:]:
        d = 0.0
        for a, b in zip(x, v):
            d += (a - b) ** 2
        ds.append((d, g))
    ds.sort(key=lambda t: t[0])
    top = ds[:K]
    wsum = 0.0
    s = 0.0
    for d, g in top:
        w = 1.0 / (1e-3 + math.sqrt(d))
        wsum += w
        s += w * g
    return s / wsum if wsum else 0.0


def run(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    cols = [c for c in FEATS if c in rows[0]]
    hist = []
    preds = []
    flagged = []
    for i, r in enumerate(rows):
        x = vec(r, cols)
        p = predict(x, hist)
        if len(preds) >= WARMUP:
            srt = sorted(preds)
            thr = srt[int(0.75 * (len(srt) - 1))]
            if (p > thr) or (p >= thr and thr > 0):
                flagged.append(i)
        preds.append(p)
        gs = 0.0
        for g in GOALS:
            val = num(r.get(g))
            gs += val if val is not None else 0.0
        hist.append((x, gs))
    return flagged


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    flagged = run(sys.argv[1])
    print("Flagged %d rows as likely worst offenders (predicted top quarter "
          "for Is_LM+ / Is_FE+)." % len(flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
