import csv
import json
import sys

import numpy as np


def load(path, keep=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    if keep is not None:
        rows = [rows[i] for i in keep if 0 <= i < len(rows)]
    return header, rows


def ranks(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def perm_p(values, mask, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for v in (values, ranks(values)):
        obs = abs(v[mask].mean() - v[~mask].mean())
        k = int(mask.sum())
        cnt = 0
        batch = 500
        done = 0
        while done < n_perm:
            b = min(batch, n_perm - done)
            idx = np.argsort(rng.random((b, len(v))), axis=1)[:, :k]
            sel = v[idx].mean(axis=1)
            tot = v.sum()
            other = (tot - v[idx].sum(axis=1)) / (len(v) - k)
            cnt += int((np.abs(sel - other) >= obs - 1e-12).sum())
            done += b
        out.append((cnt + 1) / (n_perm + 1))
    return out


def compare(y, mask, label_a, label_b):
    na, nb = int(mask.sum()), int((~mask).sum())
    if na < 3 or nb < 3:
        print(f"  {label_a} n={na}, {label_b} n={nb}: too few rows to tell -> SAME")
        return "SAME"
    ma, mb = y[mask].mean(), y[~mask].mean()
    pm, pr = perm_p(y, mask)
    print(f"  {label_a}: n={na} mean={ma:.4g} median={np.median(y[mask]):.4g}")
    print(f"  {label_b}: n={nb} mean={mb:.4g} median={np.median(y[~mask]):.4g}")
    print(f"  permutation p (means)={pm:.4f}, (ranks)={pr:.4f}")
    verdict = "DIFFERENT" if (pm < 0.05 and pr < 0.05) else "SAME"
    print(f"  -> {verdict}")
    return verdict


def main():
    path = sys.argv[1]
    keep = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, keep)
    gi = header.index("Aws-theano-")
    bi = header.index("batch_size")
    ci = header.index("coin") if "coin" in header else None

    y, bs, coin = [], [], []
    for r in rows:
        try:
            if r[gi].strip() == "?" or r[bi].strip() == "?":
                continue
            yv = float(r[gi])
            bv = float(r[bi])
        except (ValueError, IndexError):
            continue
        c = r[ci].strip() if ci is not None and ci < len(r) else None
        y.append(yv)
        bs.append(bv)
        coin.append(c)
    y = np.array(y)
    bs = np.array(bs)

    print("Question: does batch size 1 vs. other batch sizes change the training bill (Aws-theano-)?")
    mask = bs == 1
    named = compare(y, mask, "batch_size=1", "batch_size!=1")

    coin_res = "SAME"
    if ci is not None:
        cm = np.array([c == "heads" for c in coin])
        valid = np.array([c in ("heads", "tails") for c in coin])
        print("Check: coin heads vs tails")
        coin_res = compare(y[valid], cm[valid], "heads", "tails")

    if named == "DIFFERENT":
        d = y[mask].mean() - y[~mask].mean()
        print(f"Answer: yes, the data agrees; batch size 1 bills are {'higher' if d > 0 else 'lower'} on average.")
    else:
        print("Answer: no clear evidence that batch size 1 changes the bill versus other sizes.")

    print("RESULT " + json.dumps({"named": named, "coin": coin_res}))


if __name__ == "__main__":
    main()
