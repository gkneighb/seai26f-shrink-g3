import sys
import json

from ask1 import load, num


def pct_ranks(header, rows, name):
    # percentile rank of each row's value for a column (missing -> None)
    if name not in header:
        return [None] * len(rows)
    j = header.index(name)
    vals = []
    for k, r in enumerate(rows):
        v = num(r[j]) if j < len(r) else None
        vals.append(v)
    srt = sorted(v for v in vals if v is not None)
    n = len(srt)
    if n == 0:
        return [None] * len(rows)
    import bisect
    out = []
    for v in vals:
        if v is None:
            out.append(None)
        else:
            lo = bisect.bisect_left(srt, v)
            hi = bisect.bisect_right(srt, v)
            out.append(((lo + hi) / 2) / n)
    return out


def rank_rows(path, top=12):
    header, rows = load(path)
    cols = {}
    for name in ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
                 "ATFD_method", "FDP_method", "LAA_method", "CINT_method",
                 "FANOUT_method", "CFNAMM_method"]:
        cols[name] = pct_ranks(header, rows, name)

    def g(name, k, default=0.0):
        v = cols[name][k]
        return default if v is None else v

    scores = []
    for k in range(len(rows)):
        lm = (g("LOC_method", k) + g("CYCLO_method", k)
              + g("MAXNESTING_method", k) + g("NOLV_method", k)) / 4
        fe = (g("ATFD_method", k) + (1 - g("LAA_method", k, 0.5))
              + (1 - g("FDP_method", k, 0.5)) + g("CINT_method", k)
              + g("CFNAMM_method", k)) / 5
        s = max(lm, fe) + 0.5 * min(lm, fe)
        scores.append((s, k))
    scores.sort(key=lambda t: (-t[0], t[1]))
    return [k for _, k in scores[:top]], dict((k, s) for s, k in scores)


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    picks, sc = rank_rows(sys.argv[1])
    print("Twelve methods to deep-review (ranked by size/complexity and "
          "foreign-data-access indicators; no goal values were inspected):")
    for k in picks:
        print("row %d: score=%.3f" % (k, sc[k]))
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
