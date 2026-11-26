import json
import sys

from ask1 import load, to_float
from ask2 import feature_cols, build_model, dist


def predict_risk(info, data, rows, ri, target_row, exclude, k=5):
    ds = []
    for i in rows:
        if i == exclude:
            continue
        ds.append((dist(info, target_row, data[i]), i))
    ds.sort()
    nb = [(d, to_float(data[i][ri])) for d, i in ds[:k]]
    ws = [1.0 / (d + 1e-6) for d, _ in nb]
    return sum(w * v for w, (_, v) in zip(ws, nb)) / sum(ws)


def num(v):
    f = float(v)
    return int(f) if f == int(f) else f


def analyse(path, t):
    header, data = load(path)
    ri = header.index("RISKS-")
    known = [i for i in range(len(data))
             if ri < len(data[i]) and data[i][ri] != "?" and to_float(data[i][ri]) is not None]
    order = sorted(known, key=lambda i: -to_float(data[i][ri]))
    nq = max(1, len(known) // 4)
    top = order[:nq]
    thr = to_float(data[top[-1]][ri])
    cols = feature_cols(header)
    info = build_model(header, data, cols, list(range(len(data))))

    row = list(data[t])
    base = predict_risk(info, data, known, ri, row, t)
    actual = to_float(row[ri]) if ri < len(row) and row[ri] != "?" else None
    in_top = (t in top) if actual is not None else base >= thr
    print(f"Riskiest-quarter threshold: RISKS- >= {thr}")
    print(f"Row {t}: RISKS-={row[ri] if ri < len(row) else '?'}, predicted {base:.3f}")
    if not in_top:
        print("This row is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    cands = {}
    spans = {}
    for c in cols:
        vals = sorted(set(r[c] for r in data if c < len(r) and r[c] != "?"))
        if header[c][0].isupper():
            vals = [v for v in vals if to_float(v) is not None]
            fs = [to_float(v) for v in vals]
            spans[c] = (max(fs) - min(fs)) if fs else 0.0
        cands[c] = vals

    def cost(c, old, new):
        if header[c][0].isupper():
            fo = to_float(old) if old != "?" else None
            if fo is None:
                return 1.0
            s = spans[c]
            return abs(fo - to_float(new)) / s if s else 0.0
        return 1.0

    changes = {}
    cur = list(row)
    total = 0.0
    cur_pred = base
    for step in range(6):
        best = None
        for c in cols:
            if header[c] in changes:
                continue
            for v in cands[c]:
                if v == cur[c]:
                    continue
                trial = list(cur)
                trial[c] = v
                p = predict_risk(info, data, known, ri, trial, t)
                cs = cost(c, cur[c], v)
                if p < thr:
                    key = (0, cs, p)
                else:
                    if p >= cur_pred:
                        continue
                    key = (1, (cur_pred - p) and cs / (cur_pred - p), p)
                if best is None or key < best[0]:
                    best = (key, c, v, p, cs)
        if best is None:
            break
        key, c, v, p, cs = best
        changes[header[c]] = num(v) if header[c][0].isupper() else v
        cur[c] = v
        cur_pred = p
        total += cs
        if p < thr:
            break

    if not changes:
        print("No change found that lowers the predicted risk.")
    else:
        print("Recommended smallest change:")
        for k, v in changes.items():
            print(f"  {k}: {row[header.index(k)]} -> {v}")
        status = "gets out of" if cur_pred < thr else "reduces risk but may not leave"
        print(f"Predicted RISKS- after change: {cur_pred:.3f} ({status} the riskiest quarter)")
    print("RESULT " + json.dumps({"changes": changes}))


def main():
    analyse(sys.argv[1], int(sys.argv[2]))


if __name__ == "__main__":
    main()
