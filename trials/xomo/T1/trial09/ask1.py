import sys, csv, json, math


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h.endswith("X")]


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def score_rows(header, rows, subset=None):
    gi = goal_indices(header)
    cands = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        if len(r) < len(header):
            continue
        vals = [to_num(r[i].strip()) for i in gi]
        if any(v is None for v in vals):
            continue
        cands.append((n, vals))
    if not cands:
        return gi, []
    lo = [min(c[1][k] for c in cands) for k in range(len(gi))]
    hi = [max(c[1][k] for c in cands) for k in range(len(gi))]
    out = []
    for n, vals in cands:
        norm = [(v - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                for k, v in enumerate(vals)]
        d = math.sqrt(sum(x * x for x in norm) / len(norm))
        out.append((d, n, vals))
    out.sort(key=lambda t: (t[0], t[1]))
    return gi, out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    gi, ranked = score_rows(header, rows, subset)
    top = ranked[:5]
    print("Best plans: closest to the ideal (all goals minimised, normalised 0..1).")
    print("row  distance  " + "  ".join(header[i] for i in gi))
    for d, n, vals in top:
        print(f"{n}  {d:.4f}  " + "  ".join(f"{v:g}" for v in vals))
    print("RESULT " + json.dumps({"best": [n for _, n, _ in top]}))


if __name__ == "__main__":
    main()
