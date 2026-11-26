import sys
import json
import ezr


def load(path):
    return list(ezr.csv(path))


def ranks(rows, at):
    vals = [(r[at] if isinstance(r[at], (int, float)) else None) for r in rows]
    idx = sorted((i for i, v in enumerate(vals) if v is not None),
                 key=lambda i: vals[i])
    out = [0.0] * len(rows)
    n = max(1, len(idx) - 1)
    j = 0
    while j < len(idx):
        k = j
        while k + 1 < len(idx) and vals[idx[k + 1]] == vals[idx[j]]:
            k += 1
        for m in range(j, k + 1):
            out[idx[m]] = ((j + k) / 2) / n
        j = k + 1
    return out


def heuristics(header, rows):
    def col(name):
        return ranks(rows, header.index(name)) if name in header else None

    def avg(lists, flip=()):
        lists = [(l, f) for l, f in zip(lists, flip) if l is not None]
        if not lists:
            return [0.0] * len(rows)
        return [sum((1 - l[i]) if f else l[i] for l, f in lists) / len(lists)
                for i in range(len(rows))]

    lm_names = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method"]
    lm = avg([col(n) for n in lm_names], [False] * 4)
    fe = avg([col("ATFD_method"), col("LAA_method"), col("FDP_method"),
              col("CFNAMM_method")], [False, True, True, False])
    return lm, fe


def goalsum(row, header):
    s = 0.0
    for i, n in enumerate(header):
        if n in ("Is_LM+", "Is_FE+") and row[i] != "?":
            s += float(row[i])
    return s


def choose(header, rows, k=12):
    lm, fe = heuristics(header, rows)
    score = [max(a, b) for a, b in zip(lm, fe)]
    order = sorted(range(len(rows)), key=lambda i: (-score[i], i))
    lmo = sorted(range(len(rows)), key=lambda i: (-lm[i], i))
    feo = sorted(range(len(rows)), key=lambda i: (-fe[i], i))
    cand = []
    for a, b in zip(lmo, feo):
        for x in (a, b):
            if x not in cand:
                cand.append(x)
        if len(cand) >= k:
            break
    cand = cand[:k]
    labelled = list(cand)
    gs = {i: goalsum(rows[i], header) for i in labelled}
    hit = sorted([i for i in labelled if gs[i] > 0],
                 key=lambda i: (-gs[i], -score[i], i))
    picks = list(hit)
    for i in order:
        if len(picks) >= k:
            break
        if i not in picks and i not in labelled:
            picks.append(i)
    for i in sorted(labelled, key=lambda i: (-score[i], i)):
        if len(picks) >= k:
            break
        if i not in picks:
            picks.append(i)
    return labelled, picks[:k], gs


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    labelled, chosen, gs = choose(header, rows)
    print("Twelve methods to deep-review, most suspect first:")
    for i in chosen:
        note = "goals seen: %g" % gs[i] if i in gs else "not labelled"
        print("row %d (%s)" % (i, note))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": chosen}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
