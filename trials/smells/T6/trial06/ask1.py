import sys
import ezr


def load(path):
    return list(ezr.csv(path))


def score_rows(header, rows):
    """Score each row by closeness to heaven on the goal columns (both maximised)."""
    t = ezr.Tbl([header] + rows)
    scored = []
    for i, r in enumerate(rows):
        d = t.disty(r)
        # tie-break: sum of goals, then lower index
        g = sum(r[c.at] for c in t.cols.y if r[c.at] != "?")
        scored.append((d, -g, i))
    scored.sort()
    return scored


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    scored = score_rows(header, rows)
    best = [i for _, _, i in scored[:5]]
    print("Smelliest methods (row numbers, 0-based), best first:")
    for d, _, i in scored[:5]:
        print("row %d  distance-to-heaven %.4f" % (i, d))
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
