import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def parse(header, rows):
    info = []
    for i, h in enumerate(header):
        isnum = h[0].isupper()
        goal = h[-1] in "+-"
        ign = h[-1] == "X"
        info.append((h, isnum, goal, ign))
    data = []
    for r in rows:
        rec = []
        for i, v in enumerate(r):
            v = v.strip()
            if v == "?" or v == "":
                rec.append(None)
            elif info[i][1]:
                try:
                    rec.append(float(v))
                except ValueError:
                    rec.append(None)
            else:
                rec.append(v)
        while len(rec) < len(header):
            rec.append(None)
        data.append(rec)
    return info, data


def main():
    path = sys.argv[1]
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    header, rows = load(path)
    info, data = parse(header, rows)
    ri = header.index("RISKS-")
    inputs = [i for i, (h, n, g, ig) in enumerate(info)
              if not g and not ig and h != "DATA"]
    risks = sorted((d[ri] for d in data if d[ri] is not None), reverse=True)
    q = max(1, (len(risks) + 3) // 4)
    cutoff = risks[q - 1]
    row = data[target]
    cur = row[ri]
    print(f"Row {target}: RISKS- = {cur}; riskiest quarter is RISKS- >= {cutoff} ({q} rows)")
    if cur is None or cur < cutoff:
        print("This plan is not in the riskiest quarter; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    rng = {}
    cands = {}
    for i in inputs:
        vals = [d[i] for d in data if d[i] is not None]
        if info[i][1]:
            rng[i] = (max(vals) - min(vals)) or 1.0
        else:
            rng[i] = 1.0
        cands[i] = sorted(set(vals), key=lambda x: str(x))

    refs = [k for k in range(len(data)) if k != target and data[k][ri] is not None]
    if len(refs) > 800:
        step = len(refs) / 800.0
        refs = [refs[int(j * step)] for j in range(800)]

    def dist1(i, a, b):
        if a is None or b is None:
            return 1.0
        if info[i][1]:
            return abs(a - b) / rng[i]
        return 0.0 if a == b else 1.0

    K = 5

    def predict(vec):
        ds = []
        for k in refs:
            d = data[k]
            s = 0.0
            for i in inputs:
                x = dist1(i, vec[i], d[i])
                s += x * x
            ds.append((s, d[ri]))
        ds.sort(key=lambda t: t[0])
        top = ds[:K]
        return sum(t[1] for t in top) / len(top)

    base = predict(row)

    def mag(ch):
        return sum(dist1(i, row[i], v) for i, v in ch.items())

    results = []

    def evaluate(ch):
        vec = list(row)
        for i, v in ch.items():
            vec[i] = v
        p = predict(vec)
        results.append((len(ch), mag(ch), p, dict(ch)))
        return p

    single = {}
    for i in inputs:
        best = None
        for v in cands[i]:
            if v == row[i]:
                continue
            p = evaluate({i: v})
            if best is None or p < best:
                best = p
        single[i] = best if best is not None else base

    def pick():
        ok = [r for r in results if r[2] < cutoff and r[2] < base]
        if ok:
            ok.sort(key=lambda r: (r[0], r[1], r[2]))
            return ok[0]
        return None

    best = pick()
    if best is None:
        top = sorted(inputs, key=lambda i: single[i])[:10]
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                for va in cands[top[a]]:
                    if va == row[top[a]]:
                        continue
                    for vb in cands[top[b]]:
                        if vb == row[top[b]]:
                            continue
                        evaluate({top[a]: va, top[b]: vb})
        best = pick()
    if best is None:
        # greedy accumulate
        ch = {}
        vec = list(row)
        curp = base
        for _ in range(len(inputs)):
            move = None
            for i in inputs:
                if i in ch:
                    continue
                for v in cands[i]:
                    if v == row[i]:
                        continue
                    t = list(vec)
                    t[i] = v
                    p = predict(t)
                    if p < curp and (move is None or p < move[0]):
                        move = (p, i, v)
            if move is None:
                break
            curp, i, v = move
            ch[i] = v
            vec[i] = v
            if curp < cutoff:
                break
        best = (len(ch), mag(ch), curp, ch)
    if best is None or not best[3]:
        results.sort(key=lambda r: r[2])
        best = results[0] if results else (0, 0, base, {})

    changes = {}
    for i, v in best[3].items():
        if info[i][1]:
            v = int(v) if float(v).is_integer() else v
        changes[header[i]] = v
    print(f"Predicted RISKS- before: {base:.2f}, after: {best[2]:.2f} (threshold {cutoff})")
    for i, v in best[3].items():
        print(f"Change {header[i]}: {row[i]} -> {changes[header[i]]}")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
