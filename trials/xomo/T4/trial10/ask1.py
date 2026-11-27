import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if any(c.strip() for c in r)]
    return header, rows


def goal_indices(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h.endswith("X")]


def analyse(path, subset=None):
    header, rows = load(path)
    gi = goal_indices(header)
    cand = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        try:
            vals = [float(r[i]) for i in gi]
        except (ValueError, IndexError):
            continue
        cand.append((n, vals))
    if not cand:
        return header, gi, []
    lo = [min(c[1][k] for c in cand) for k in range(len(gi))]
    hi = [max(c[1][k] for c in cand) for k in range(len(gi))]
    scored = []
    for n, v in cand:
        norm = [(v[k] - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0.0
                for k in range(len(gi))]
        score = (sum(x * x for x in norm) / len(norm)) ** 0.5
        scored.append((score, n, v))
    scored.sort()
    return header, gi, scored


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = set(int(x) for x in sys.argv[2:])
    header, gi, scored = analyse(path, subset)
    names = [header[i] for i in gi]
    print("Plans ranked by closeness to the ideal (all four goals minimised, normalised 0-1).")
    print("Lower score is better. Goals:", ", ".join(names))
    best = scored[:5]
    for s, n, v in best:
        print(f"row {n}: score={s:.3f} " +
              " ".join(f"{nm}={x:g}" for nm, x in zip(names, v)))
    print("RESULT " + json.dumps({"best": [n for _, n, _ in best]}))


if __name__ == "__main__":
    main()
