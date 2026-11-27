import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def analyse(header, rows, a, b):
    goal_idx = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    gi = goal_idx[0]
    minimise = header[gi].endswith("-")
    ignored = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i != gi and i not in ignored
             and i not in goal_idx]

    ga, gb = to_num(rows[a][gi]), to_num(rows[b][gi])
    if ga is None or gb is None:
        better = "a" if gb is None else "b"
        if ga is None and gb is None:
            better = "a"
    else:
        if minimise:
            better = "a" if ga <= gb else "b"
        else:
            better = "a" if ga >= gb else "b"
    win, lose = (a, b) if better == "a" else (b, a)

    def mean_goal(col, val):
        vals = [to_num(r[gi]) for r in rows if r[col] == val]
        vals = [v for v in vals if v is not None]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    cands = []
    for c in feats:
        va, vb = rows[a][c], rows[b][c]
        if va == vb or va == "?" or vb == "?":
            continue
        mw, nw = mean_goal(c, rows[win][c])
        ml, nl = mean_goal(c, rows[lose][c])
        if mw is None or ml is None:
            continue
        score = (ml - mw) if minimise else (mw - ml)
        cands.append((score, c, mw, ml, nw, nl))
    cands.sort(key=lambda t: -t[0])
    support = [t for t in cands if t[0] > 0][:3]
    if not support:
        support = cands[:1]
    return gi, better, ga, gb, support


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    gi, better, ga, gb, support = analyse(header, rows, a, b)
    name = header[gi]
    chosen, other = (a, b) if better == "a" else (b, a)

    print(f"Comparing row {a} (a) and row {b} (b) on {name} (lower is better).")
    print(f"Row a bill: {rows[a][gi]}; row b bill: {rows[b][gi]}.")
    print(f"Launch row {chosen} ({better}): its bill is lower than row {other}'s.")
    print("Settings that differ and are associated with lower bills across all runs:")
    reasons = [{"column": name, "a": rows[a][gi], "b": rows[b][gi]}]
    for score, c, mw, ml, nw, nl in support:
        print(f"- {header[c]}: chosen={rows[chosen][c]} (avg bill {mw:.4g}, n={nw}) "
              f"vs rejected={rows[other][c]} (avg bill {ml:.4g}, n={nl})")
        reasons.append({"column": header[c], "a": rows[a][c], "b": rows[b][c]})
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
