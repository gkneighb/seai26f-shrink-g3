import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return 0.0


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    gi = [idx[g] for g in goals]
    # Rank by sum of goals, tie-break by heuristic complexity
    scores = []
    for n, row in enumerate(rows):
        g = sum(num(row[i]) for i in gi if i < len(row))
        def get(name):
            i = idx.get(name)
            return num(row[i]) if i is not None and i < len(row) else 0.0
        h = (get("LOC_method") / 100.0 + get("CYCLO_method") / 20.0
             + get("ATFD_method") / 5.0 + get("FDP_method") / 5.0
             + get("MAXNESTING_method") / 5.0 + get("CINT_method") / 20.0)
        scores.append((g, h, n))
    scores.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return scores


def main():
    header, rows = load(sys.argv[1])
    scores = score_rows(header, rows)
    top = scores[:5]
    print("Smelliest methods (row, goals hit, heuristic complexity):")
    for g, h, n in top:
        print(f"row {n}: smells={g:.0f} complexity={h:.2f}")
    print("RESULT " + json.dumps({"best": [n for _, _, n in top]}))


if __name__ == "__main__":
    main()
