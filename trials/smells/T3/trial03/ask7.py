import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def ranks(vals):
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    n = max(len(vals) - 1, 1)
    for p, i in enumerate(idx):
        out[i] = p / n
    return out


def score_rows(header, rows):
    col = {h: i for i, h in enumerate(header)}

    def get(name):
        i = col[name]
        return [num(r[i]) if i < len(r) else None for r in rows]

    def rk(name, invert=False):
        v = get(name)
        v = [(0.0 if x is None else (-x if invert else x)) for x in v]
        return ranks(v)

    lm = [sum(t) / 4 for t in zip(rk("LOC_method"), rk("CYCLO_method"),
                                  rk("MAXNESTING_method"), rk("NOLV_method"))]
    fe = [sum(t) / 3 for t in zip(rk("ATFD_method"), rk("LAA_method", True),
                                  rk("FDP_method", True))]
    return [max(a, b) + 0.5 * min(a, b) for a, b in zip(lm, fe)]


def main():
    path = sys.argv[1]
    header, rows = load(path)
    subset = [int(a) for a in sys.argv[2:] if a.isdigit()]
    cand_rows = subset if subset else list(range(len(rows)))
    sc = score_rows(header, rows)
    order = sorted(cand_rows, key=lambda i: -sc[i])
    cands = order[:24]
    to_label = cands[::2][:12]
    gi = [header.index("Is_LM+"), header.index("Is_FE+")]
    hits = []
    for i in to_label:
        g = [num(rows[i][j]) or 0 for j in gi]
        hits.append((sum(g), i))
    positives = [i for s, i in sorted(hits, key=lambda t: -t[0]) if s > 0]
    picks = positives[:]
    for i in cands:
        if len(picks) >= 12:
            break
        if i not in to_label and i not in picks:
            picks.append(i)
    for i in order:
        if len(picks) >= 12:
            break
        if i not in picks and i not in to_label:
            picks.append(i)
    print("Recommended methods to deep-review (row numbers, best first):")
    for i in picks:
        print(i, round(sc[i], 3))
    print("RESULT " + json.dumps({"labelled": to_label, "picks": picks}))


if __name__ == "__main__":
    main()
