import sys
from ezr import Tbl, csv


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def main(path, a, b):
    raw = raw_rows(path)
    names, data = raw[0], raw[1:]
    tbl = Tbl(csv(path))
    ra, rb = tbl.rows[a], tbl.rows[b]
    ya = tbl.disty(ra)
    yb = tbl.disty(rb)
    winner = "a" if ya <= yb else "b"
    loser = "b" if winner == "a" else "a"
    wr, lr = (ra, rb) if winner == "a" else (rb, ra)

    print("Plan A (row %d) distance to ideal: %.3f; Plan B (row %d): %.3f (lower is better)."
          % (a, ya, b, yb))
    if winner == "b":
        print("Note: the data favours plan B, not plan A, so the case for A does not hold up.")
    else:
        print("The data supports plan A.")

    reasons, against = [], []
    for c in tbl.cols.y:
        nw = c.norm(wr[c.at])
        nl = c.norm(lr[c.at])
        if nw == "?" or nl == "?":
            continue
        gap = abs(nw - c.heaven) - abs(nl - c.heaven)
        label = c.name.rstrip("-+")
        if gap < 0:
            reasons.append((gap, c))
            print("- %s is better in plan %s (%s vs %s; lower is better)."
                  % (label, winner.upper(), data[a if winner == "a" else b][c.at],
                     data[a if loser == "a" else b][c.at]))
        elif gap > 0:
            against.append(c)
            print("- Caveat: %s is worse in plan %s (%s vs %s)."
                  % (label, winner.upper(), data[a if winner == "a" else b][c.at],
                     data[a if loser == "a" else b][c.at]))
    reasons.sort(key=lambda t: t[0])
    cols = [c for _, c in reasons]
    if not cols:
        cols = list(tbl.cols.y)
    out = [{"column": names[c.at], "a": data[a][c.at], "b": data[b][c.at]}
           for c in cols]
    import json
    print("RESULT " + json.dumps({"better": winner, "reasons": out}))


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
