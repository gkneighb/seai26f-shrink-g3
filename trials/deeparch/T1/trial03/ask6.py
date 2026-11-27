import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if r]
    return header, rows


def role(name):
    ignore = name.endswith("X")
    goal = None
    if name.endswith("+"):
        goal = "max"
    elif name.endswith("-"):
        goal = "min"
    return ignore, goal


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def analyse(path, a, b):
    header, rows = load(path)
    gi = None
    for i, h in enumerate(header):
        ign, g = role(h)
        if g and not ign and gi is None:
            gi = i
    feats = [i for i, h in enumerate(header)
             if i != gi and not role(h)[0] and not role(h)[1]]
    sign = 1 if role(header[gi])[1] == "min" else -1
    ra, rb = rows[a], rows[b]
    ga, gb = num(ra[gi]), num(rb[gi])
    if ga is None and gb is None:
        winner = "a"
    elif gb is None:
        winner = "a"
    elif ga is None:
        winner = "b"
    else:
        winner = "a" if sign * ga <= sign * gb else "b"

    vals = [(num(r[gi]), r) for r in rows]
    vals = [(g, r) for g, r in vals if g is not None]
    gmean = sum(g for g, _ in vals) / len(vals) if vals else 0.0
    k = 2.0

    def smooth(col, v):
        gs = [g for g, r in vals if r[col] == v]
        return (sum(gs) + k * gmean) / (len(gs) + k), len(gs)

    win, lose = (ra, rb) if winner == "a" else (rb, ra)
    cands = []
    for c in feats:
        if ra[c] == rb[c] or "?" in (ra[c], rb[c]):
            continue
        mw, nw = smooth(c, win[c])
        ml, nl = smooth(c, lose[c])
        gap = sign * (ml - mw)  # positive: winner's value associated with a better bill
        cands.append((gap, c, mw, nw, ml, nl))
    cands.sort(key=lambda t: -t[0])
    good = [t for t in cands if t[0] > 0][:3]
    if not good:
        good = cands[:3]

    name = header[gi]
    print(f"Comparing row {a} (config a) with row {b} (config b) on {name} (lower is better).")
    print(f"Row {a}: {name} = {ra[gi]}   Row {b}: {name} = {rb[gi]}")
    print(f"Launch config {winner} (row {a if winner == 'a' else b}): "
          f"it has the lower predicted/observed bill.")
    if good:
        print("Settings that differ, where the chosen config's value historically goes with a cheaper bill:")
        for gap, c, mw, nw, ml, nl in good:
            print(f"  {header[c]}: a={ra[c]} b={rb[c]} "
                  f"(chosen value {win[c]}: avg bill {mw:.4g} over {nw} runs; "
                  f"other value {lose[c]}: avg bill {ml:.4g} over {nl} runs)")
    else:
        print("No differing settings to report.")
    reasons = [{"column": header[t[1]], "a": ra[t[1]], "b": rb[t[1]]} for t in good]
    print("RESULT " + json.dumps({"better": winner, "reasons": reasons}))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
