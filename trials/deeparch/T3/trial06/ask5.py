import csv
import sys
import json
from collections import defaultdict


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def conv(s):
    v = num(s)
    if v is None:
        return s
    return int(v) if v == int(v) else v


def analyze(path, picked):
    header, rows = load(path)
    goal = "Aws-theano-"
    gi = header.index(goal)
    ys = [num(r[gi]) if gi < len(r) else None for r in rows]
    valid = [i for i, y in enumerate(ys) if y is not None]
    if not valid:
        print("no usable data")
        return []
    if picked:
        exp = set(i for i in picked if i in set(valid))
        label = "the selected rows"
    if not picked or not exp:
        s = sorted(ys[i] for i in valid)
        thr = s[int(0.75 * (len(s) - 1))]
        exp = set(i for i in valid if ys[i] >= thr)
        label = "the most expensive quarter of runs (cost >= %.4g)" % thr
    n = len(valid)
    base = len(exp) / n
    mean_all = sum(ys[i] for i in valid) / n
    print("Rows: %d, mean bill %.4g. Explaining %s (%d rows)." % (n, mean_all, label, len(exp)))
    cands = []
    for ci, c in enumerate(header):
        if ci == gi or c.endswith("X"):
            continue
        groups = defaultdict(list)
        for i in valid:
            if ci < len(rows[i]) and rows[i][ci] != "?":
                groups[rows[i][ci]].append(i)
        for v, idx in groups.items():
            if len(idx) < 3:
                continue
            k = sum(1 for i in idx if i in exp)
            prec = k / len(idx)
            rec = k / len(exp)
            lift = prec / base if base else 0
            if lift <= 1.2:
                continue
            m = sum(ys[i] for i in idx) / len(idx)
            cands.append((prec * rec * lift, c, v, len(idx), prec, lift, m))
    cands.sort(reverse=True)
    out, per = [], defaultdict(int)
    for sc, c, v, cnt, prec, lift, m in cands:
        if per[c] >= 2:
            continue
        per[c] += 1
        out.append({"column": c, "value": conv(v)})
        print("%s = %s: %d runs, %.0f%% expensive (%.1fx baseline), mean bill %.4g"
              % (c, v, cnt, 100 * prec, lift, m))
        if len(out) >= 6:
            break
    if not out:
        print("No single knob value clearly separates expensive runs.")
    return out


def main():
    path = sys.argv[1]
    picked = []
    for a in sys.argv[2:]:
        try:
            picked.append(int(a))
        except ValueError:
            pass
    out = analyze(path, picked)
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
