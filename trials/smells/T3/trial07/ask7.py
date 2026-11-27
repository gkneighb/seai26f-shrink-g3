import sys, csv
import numpy as np

LM = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method", "CC_method", "CM_method"]
FE = ["ATFD_method", "FDP_method", "CFNAMM_method", "CINT_method", "FANOUT_method"]
FE_NEG = ["LAA_method"]


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def col(header, rows, name):
    if name not in header:
        return None
    i = header.index(name)
    out = []
    for r in rows:
        try:
            out.append(float(r[i]))
        except (ValueError, IndexError):
            out.append(np.nan)
    return np.array(out)


def pct(x):
    x = np.where(np.isnan(x), np.nanmedian(x) if not np.all(np.isnan(x)) else 0, x)
    order = x.argsort(kind="stable").argsort()
    ranks = order / max(len(x) - 1, 1)
    # ties: average by value
    for v in np.unique(x):
        m = x == v
        ranks[m] = ranks[m].mean()
    return ranks


def group(header, rows, pos, neg=()):
    parts = []
    for n in pos:
        c = col(header, rows, n)
        if c is not None:
            parts.append(pct(c))
    for n in neg:
        c = col(header, rows, n)
        if c is not None:
            parts.append(1 - pct(c))
    if not parts:
        return np.zeros(len(rows))
    return np.mean(parts, axis=0)


def main():
    header, rows = load(sys.argv[1])
    lm = group(header, rows, LM)
    fe = group(header, rows, FE, FE_NEG)
    score = np.maximum(lm, fe) + 0.5 * (lm + fe)
    order = np.argsort(-score, kind="stable")
    picks = [int(i) for i in order[:12]]
    print("Twelve methods to deep-review (ranked by size/complexity for Long Method "
          "and foreign-data access/coupling for Feature Envy; no goal values inspected):")
    for i in picks:
        print(f"row {i}: score={score[i]:.3f} LM-like={lm[i]:.2f} FE-like={fe[i]:.2f}")
    print("RESULT " + __import__("json").dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
