import sys, json
import numpy as np
from ezr import csv


def build(path, only=None):
    rows = list(csv(path))
    names, data = rows[0], rows[1:]
    data = [list(r) + ["?"] * (len(names) - len(r)) for r in data]
    idx = list(range(len(data))) if only is None else only
    xi = [i for i, n in enumerate(names) if not n.endswith(("+", "-", "X"))]
    feats = []
    for i in xi:
        col = [data[r][i] for r in idx]
        nums = [isinstance(v, (int, float)) for v in col]
        if sum(nums) >= max(1, len(col) // 2):
            v = np.array([float(x) if isinstance(x, (int, float)) else np.nan
                          for x in col])
            med = np.nanmedian(v) if not np.all(np.isnan(v)) else 0.0
            v = np.where(np.isnan(v), med, v)
            v = np.sign(v) * np.log1p(np.abs(v))
            m = np.median(v)
            q1, q3 = np.percentile(v, [25, 75])
            s = q3 - q1
            if s < 1e-9:
                s = v.std()
            if s < 1e-9:
                continue
            feats.append((v - m) / s)
        else:
            cats = {}
            for x in col:
                cats[x] = cats.get(x, 0) + 1
            for k, c in cats.items():
                if k == "?" or c == len(col):
                    continue
                feats.append(np.array([1.0 if x == k else 0.0 for x in col]))
    if not feats:
        return idx, np.zeros((len(idx), 1))
    X = np.clip(np.vstack(feats).T, -20, 20)
    return idx, X


def strange(path, only=None, k=5, top=5):
    idx, X = build(path, only)
    n = len(idx)
    if n == 0:
        return [], []
    kk = max(1, min(k, n - 1))
    score = np.zeros(n)
    sq = (X ** 2).sum(axis=1)
    step = 500
    for s in range(0, n, step):
        blk = X[s:s + step]
        d2 = sq[s:s + step, None] + sq[None, :] - 2 * blk @ X.T
        d2 = np.sqrt(np.maximum(d2, 0)) / np.sqrt(X.shape[1])
        for j in range(blk.shape[0]):
            d2[j, s + j] = np.inf
        if n > 1:
            part = np.partition(d2, kk - 1, axis=1)[:, :kk]
            score[s:s + step] = part.mean(axis=1)
    order = sorted(range(n), key=lambda j: (-score[j], idx[j]))[:top]
    return [idx[j] for j in order], [float(score[j]) for j in order]


def main():
    only = None
    if len(sys.argv) > 2:
        only = [int(x) for a in sys.argv[2:] for x in a.replace(",", " ").split()]
    best, sc = strange(sys.argv[1], only)
    print("Methods least like the rest of the codebase (distance to nearest neighbours")
    print("over size/coupling/structure metrics; large = unusual, possibly generated):")
    for r, s in zip(best, sc):
        print("row %d: strangeness=%.3f" % (r, s))
    print("RESULT " + json.dumps({"strange": best}))


if __name__ == "__main__":
    main()
