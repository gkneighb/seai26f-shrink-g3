import sys
import csv
import json


GOALS = ["Is_LM+", "Is_FE+"]
SMELL_FEATURES = ["ATFD_method", "FDP_method", "LOC_method", "CYCLO_method",
                  "MAXNESTING_method", "NOLV_method", "CFNAMM_method",
                  "FANOUT_method", "CINT_method", "LAA_method"]


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def score_rows(header, rows, candidates):
    idx = {h: i for i, h in enumerate(header)}
    goal_idx = [idx[g] for g in GOALS if g in idx]
    feats = [idx[f] for f in SMELL_FEATURES if f in idx]
    ranges = {}
    for j in feats:
        vals = [num(rows[k][j]) for k in candidates if j < len(rows[k])]
        vals = [v for v in vals if v is not None]
        if vals:
            ranges[j] = (min(vals), max(vals))
    scores = {}
    for k in candidates:
        row = rows[k]
        g = 0.0
        for j in goal_idx:
            v = num(row[j]) if j < len(row) else None
            if v:
                g += v
        h = 0.0
        for j, (lo, hi) in ranges.items():
            v = num(row[j]) if j < len(row) else None
            if v is not None and hi > lo:
                h += (v - lo) / (hi - lo)
        # laa is better when low (access to own attributes) -> invert
        if idx.get("LAA_method") in ranges:
            j = idx["LAA_method"]
            lo, hi = ranges[j]
            v = num(row[j]) if j < len(row) else None
            if v is not None and hi > lo:
                h -= 2 * (v - lo) / (hi - lo)
                h += 0  # net effect: inverted contribution
        scores[k] = (g, h)
    return scores


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    candidates = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit() and int(p) < len(rows):
                    sel.append(int(p))
        if sel:
            candidates = sel
    scores = score_rows(header, rows, candidates)
    ranked = sorted(candidates, key=lambda k: scores[k], reverse=True)
    best = ranked[:5]
    idx = {h: i for i, h in enumerate(header)}
    print("Smelliest methods (ranked by Is_LM+/Is_FE+ flags, then "
          "size/coupling/complexity indicators):")
    for k in best:
        g, h = scores[k]
        r = rows[k]
        info = ", ".join(
            "%s=%s" % (f, r[idx[f]]) for f in
            ["ATFD_method", "FDP_method", "LOC_method", "CYCLO_method", "LAA_method"]
            if f in idx)
        print("row %d: smell flags=%d, indicator score=%.2f (%s)" % (k, int(g), h, info))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
