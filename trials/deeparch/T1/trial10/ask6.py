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
    except (TypeError, ValueError):
        return None


def analyse(header, rows, a, b):
    goal = None
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goal = i
            break
    maximise = header[goal].endswith("+")
    ra, rb = rows[a], rows[b]
    ga, gb = to_num(ra[goal]), to_num(rb[goal])

    if ga is None and gb is None:
        better = "a"
    elif ga is None:
        better = "b"
    elif gb is None:
        better = "a"
    elif ga == gb:
        better = "a"
    else:
        better = "a" if (ga > gb) == maximise else "b"

    win, lose = (ra, rb) if better == "a" else (rb, ra)

    # evidence: for each differing symbol column, compare mean goal of rows sharing each value
    cands = []
    for i, h in enumerate(header):
        if i == goal or h.endswith("X") or h[:1].isupper():
            continue
        va, vb = ra[i], rb[i]
        if va == vb or va == "?" or vb == "?":
            continue
        def mean(v):
            xs = [to_num(r[goal]) for r in rows if r[i] == v and to_num(r[goal]) is not None]
            return sum(xs) / len(xs) if xs else None
        mw, ml = mean(win[i]), mean(lose[i])
        if mw is None or ml is None:
            continue
        gap = (mw - ml) if maximise else (ml - mw)
        if gap > 0:
            cands.append((gap, h, mw, ml))
    cands.sort(reverse=True)
    cands = cands[:3]

    reasons = [{"column": header[goal], "a": ra[goal], "b": rb[goal]}]
    idx = {h: i for i, h in enumerate(header)}
    for gap, h, mw, ml in cands:
        reasons.append({"column": h, "a": ra[idx[h]], "b": rb[idx[h]]})
    return goal, better, reasons, cands, ra, rb


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, rows = load(path)
    goal, better, reasons, cands, ra, rb = analyse(header, rows, a, b)
    name = header[goal]
    print(f"Comparing row {a} (a) and row {b} (b) on {name} (lower is better).")
    print(f"Row a bill: {ra[goal]}; row b bill: {rb[goal]}.")
    print(f"Launch row {a if better == 'a' else b} ({better}): it has the lower bill.")
    if cands:
        print("Settings that differ and are associated with lower bills across the data:")
        for gap, h, mw, ml in cands:
            i = header.index(h)
            print(f"  {h}: a={ra[i]}, b={rb[i]} "
                  f"(mean bill {mw:.4g} for the chosen value vs {ml:.4g} for the other)")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
