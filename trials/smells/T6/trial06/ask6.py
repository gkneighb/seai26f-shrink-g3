import sys
import json
import ezr
import ask1


def explain(header, rows, a, b, top=5):
    scored = ask1.score_rows(header, rows)
    key = {i: (d, g) for d, g, i in scored}
    better = "a" if key[a] <= key[b] else "b"
    t = ezr.Tbl([header] + rows)
    ra, rb = rows[a], rows[b]
    goals, others = [], []
    for c in t.cols.all:
        if c.name.endswith("X"):
            continue
        va, vb = ra[c.at], rb[c.at]
        if va == vb:
            continue
        gap = c.dist(va, vb)
        if c in t.cols.y:
            goals.append((-gap, c.at, c.name, va, vb))
        else:
            others.append((-gap, c.at, c.name, va, vb))
    goals.sort()
    others.sort()
    chosen = goals + others[:top]
    reasons = [{"column": n, "a": va, "b": vb} for _, _, n, va, vb in chosen]
    return better, reasons, key


def main(path, picks=None):
    data = ask1.load(path)
    header, rows = data[0], data[1:]
    a, b = int(picks[0]), int(picks[1])
    better, reasons, key = explain(header, rows, a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    print("Row %d is flagged more strongly than row %d "
          "(distance-to-heaven %.4f vs %.4f)." % (win, lose, key[win][0], key[lose][0]))
    print("What differs most (row a=%d, row b=%d):" % (a, b))
    for r in reasons:
        print("  %s: a=%s b=%s" % (r["column"], r["a"], r["b"]))
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
