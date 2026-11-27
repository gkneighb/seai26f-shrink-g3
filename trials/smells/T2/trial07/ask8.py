import sys
import json

from ask1 import load, SMELL_FEATURES, GOALS
from ask2 import to_num, is_missing, split_rows


def prep(header, rows, target):
    idx, gidx, labeled, unlabeled = split_rows(header, rows)
    fidx = [i for i, h in enumerate(header)
            if i not in gidx and h and h[0].isupper() and not h.endswith("X")]
    raw = {}
    for k, r in enumerate(rows):
        raw[k] = [to_num(r[j]) if j < len(r) and not is_missing(r[j]) else None
                  for j in fidx]
    lo, hi = [], []
    for c in range(len(fidx)):
        v = [raw[k][c] for k in raw if raw[k][c] is not None]
        lo.append(min(v) if v else 0.0)
        hi.append(max(v) if v else 0.0)
    train = [k for k in labeled if k != target]
    ys = {}
    for k in train:
        ys[k] = [to_num(rows[k][j]) for j in gidx]
    return gidx, fidx, raw, lo, hi, train, ys


def make_predictor(raw, lo, hi, train, ys, ngoals, k_nn=7):
    nf = len(lo)
    scale = [(hi[c] - lo[c]) if hi[c] > lo[c] else None for c in range(nf)]
    tx = {k: [None if v is None or scale[c] is None else (v - lo[c]) / scale[c]
              for c, v in enumerate(raw[k])] for k in train}

    def predict(x):
        nx = [None if v is None or scale[c] is None else (v - lo[c]) / scale[c]
              for c, v in enumerate(x)]
        ds = []
        for k in train:
            t = tx[k]
            s = 0.0
            n = 0
            for a, b in zip(nx, t):
                if a is None or b is None:
                    continue
                s += (a - b) ** 2
                n += 1
            ds.append(((s / n) ** 0.5 if n else 1e9, k))
        ds.sort(key=lambda t: t[0])
        near = ds[:k_nn]
        out = []
        for g in range(ngoals):
            w = tot = 0.0
            for d, k in near:
                ww = 1.0 / (d + 0.05)
                w += ww
                tot += ww * ys[k][g]
            out.append(tot / w if w else 0.0)
        return out
    return predict, scale


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def analyse(path, target):
    header, rows = load(path)
    if target < 0 or target >= len(rows):
        print("invalid row")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    gidx, fidx, raw, lo, hi, train, ys = prep(header, rows, target)
    names = [header[j] for j in fidx]
    if not train or not gidx:
        print("Not enough labeled data.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    predict, scale = make_predictor(raw, lo, hi, train, ys, len(gidx))
    x = list(raw[target])
    p0 = max(predict(x))
    cur = [rows[target][j] if j < len(rows[target]) else "?" for j in gidx]
    curv = [to_num(v) for v in cur]
    flagged = any(v is not None and v > 0 for v in curv)
    print("Row %d current flags: %s" % (
        target, ", ".join("%s=%s" % (header[j], v) for j, v in zip(gidx, cur))))
    if not flagged:
        print("This method is not flagged; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    thr = 0.49 if p0 >= 0.5 else p0 * 0.5

    pref = [c for c, h in enumerate(names) if h in SMELL_FEATURES]
    pref += [c for c, h in enumerate(names)
             if h in ("NOP_method", "CC_method", "NOAV_method", "MaMCL_method",
                      "CM_method", "NMCS_method")]
    pref = [c for c in pref if scale[c] is not None]

    def cands(c):
        u = sorted(set(raw[k][c] for k in train if raw[k][c] is not None))
        if len(u) > 12:
            u = sorted(set(u[int(i * (len(u) - 1) / 11)] for i in range(12)))
        return u

    cand_vals = {c: cands(c) for c in pref}
    changes = {}
    done = False
    for step in range(5):
        best_flip = None
        best_red = None
        for c in pref:
            if c in changes:
                continue
            for v in cand_vals[c]:
                if x[c] is not None and v == x[c]:
                    continue
                y = list(x)
                y[c] = v
                o = max(predict(y))
                dlt = abs(v - (x[c] if x[c] is not None else 0)) / scale[c]
                if o <= thr:
                    if best_flip is None or dlt < best_flip[0]:
                        best_flip = (dlt, c, v)
                if best_red is None or (o, dlt) < (best_red[0], best_red[1]):
                    best_red = (o, dlt, c, v)
        if best_flip:
            _, c, v = best_flip
            changes[c] = v
            x[c] = v
            done = True
            break
        if best_red is None:
            break
        _, _, c, v = best_red
        changes[c] = v
        x[c] = v
    out = {names[c]: fmt(v) for c, v in changes.items()}
    print("Estimated smell probability before: %.2f" % p0)
    print("Estimated after change: %.2f%s" % (
        max(predict(x)), "" if done else " (could not fully clear; best effort)"))
    print("Smallest recommended change:")
    for c, v in changes.items():
        print("  %s: %s -> %s" % (names[c], raw[target][c], fmt(v)))
    print("RESULT " + json.dumps({"changes": out}))


def main():
    if len(sys.argv) < 3:
        print("usage: script <csv> <row number>")
        return
    t = sys.argv[2].strip()
    if not t.lstrip("-").isdigit():
        print("need a row number")
        return
    analyse(sys.argv[1], int(t))


if __name__ == "__main__":
    main()
