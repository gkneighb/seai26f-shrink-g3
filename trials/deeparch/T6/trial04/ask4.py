import sys, json
from ezr import csv, Tbl


def flag_stream(rows, header, k=5, warm=8):
    tbl = Tbl([header])
    y = tbl.cols.y[0]
    known = []      # labelled rows seen so far
    flagged = []
    for i, row in enumerate(rows):
        decide = False
        if len(known) >= warm:
            ys = sorted(r[y.at] for r in known)
            q = ys[max(0, (len(ys) - 1) // 4)]
            ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(known)),
                        key=lambda p: (p[0], p[1]))[:k]
            ws = [1.0 / (d + 1e-3) for d, _ in ds]
            good = sum(w for w, (_, j) in zip(ws, ds) if known[j][y.at] <= q)
            decide = good / sum(ws) >= 0.5
        if decide:
            flagged.append(i)
        # goals are revealed only after the decision
        tbl.add(row)
        if row[y.at] != "?":
            known.append(row)
    return flagged


def main(argv):
    data = list(csv(argv[1]))
    header, rows = data[0], data[1:]
    flagged = flag_stream(rows, header)
    print("Flagged %d of %d arriving configs as likely cheap (best quarter of bills)"
          % (len(flagged), len(rows)))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv)
