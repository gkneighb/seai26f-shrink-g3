import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def analyse(path, ia, ib):
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    feats = [i for i, h in enumerate(header)
             if i != goal_idx and not h.endswith("X")]
    ra, rb = rows[ia], rows[ib]
    ga, gb = to_num(ra[goal_idx]), to_num(rb[goal_idx])
    if ga is None and gb is None:
        better = "a"
    elif gb is None:
        better = "a"
    elif ga is None:
        better = "b"
    else:
        better = "a" if ga <= gb else "b"

    # Average bill for rows sharing each value of a column (symbol columns).
    def group_mean(col, val):
        vals = [to_num(r[goal_idx]) for r in rows
                if len(r) > col and r[col] == val]
        vals = [v for v in vals if v is not None]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    cands = []
    for c in feats:
        va, vb = ra[c], rb[c]
        if va == vb or va == "?" or vb == "?":
            continue
        ma, na = group_mean(c, va)
        mb, nb = group_mean(c, vb)
        if ma is None or mb is None:
            continue
        # advantage for the winner: loser's group mean minus winner's group mean
        adv = (mb - ma) if better == "a" else (ma - mb)
        cands.append((adv, c, va, vb, ma, na, mb, nb))
    cands.sort(reverse=True)
    chosen = [x for x in cands if x[0] > 0][:3]
    if not chosen:
        chosen = cands[:1]

    win, lose = (ia, ib) if better == "a" else (ib, ia)
    print(f"Row {ia} (a) bill: {ra[goal_idx]}; row {ib} (b) bill: {rb[goal_idx]}.")
    print(f"Launch row {win}: it has the lower training bill than row {lose}"
          f" (lower is better).")
    print("Settings that differ and, across all runs in the data, "
          "are associated with the bill:")
    reasons = []
    for adv, c, va, vb, ma, na, mb, nb in chosen:
        print(f"- {header[c]}: a={va} (avg bill {ma:.4g} over {na} runs), "
              f"b={vb} (avg bill {mb:.4g} over {nb} runs)")
        reasons.append({"column": header[c], "a": va, "b": vb})
    return better, reasons


def main():
    path = sys.argv[1]
    ia, ib = int(sys.argv[2]), int(sys.argv[3])
    better, reasons = analyse(path, ia, ib)
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
