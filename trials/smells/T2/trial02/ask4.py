import sys
import json

from ask1 import load, num
from ask2 import fnum, setup


PROXIES = ["LOC_method", "CYCLO_method", "ATFD_method", "FANOUT_method",
           "MAXNESTING_method", "NOLV_method", "CFNAMM_method", "FDP_method",
           "LAA_method", "CINT_method"]


def run(path, warm=20, k=7):
    header, rows = load(path)
    goals, feats = setup(header)
    pidx = [header.index(n) for n in PROXIES if n in header]
    lo = {}
    hi = {}
    pmax = {i: 0.0 for i in pidx}
    hist = []      # (feature raw vector, goal sum)
    pscores = []   # predicted scores at arrival time
    flagged = []

    def val(r, i):
        return fnum(r[i]) if i < len(r) else None

    for n, r in enumerate(rows):
        raw = [val(r, i) for i in feats]
        # proxy score using only past maxima
        p = 0.0
        for i in pidx:
            v = val(r, i)
            if v is not None and pmax[i] > 0:
                p += min(v / pmax[i], 1.0)
        p /= max(len(pidx), 1)

        score = None
        if len(hist) >= warm:
            def norm(vec):
                out = []
                for j, i in enumerate(feats):
                    v = vec[j]
                    if v is None or i not in lo:
                        out.append(0.0)
                        continue
                    span = hi[i] - lo[i]
                    out.append((v - lo[i]) / span if span > 0 else 0.0)
                return out
            q = norm(raw)
            ds = []
            for vec, g in hist:
                w = norm(vec)
                ds.append((sum((a - b) ** 2 for a, b in zip(q, w)), g))
            ds.sort(key=lambda t: t[0])
            ds = ds[:k]
            tot = ws = 0.0
            for d, g in ds:
                wt = 1.0 / (1e-6 + d ** 0.5)
                tot += wt
                ws += wt * g
            ghat = ws / tot if tot else 0.0
            score = ghat * 1000 + p * 1.0
            srt = sorted(pscores)
            thr = srt[int(0.75 * (len(srt) - 1))] if srt else 0.0
            if score > thr or (score >= thr and ghat > 0):
                flagged.append(n)
            pscores.append(score)
        else:
            pscores.append(p)

        # learn from this row (goals revealed after decision)
        gs = 0.0
        for g in goals:
            v = num(r[g]) if g < len(r) else None
            if v:
                gs += v
        hist.append((raw, gs))
        for j, i in enumerate(feats):
            v = raw[j]
            if v is None:
                continue
            if i not in lo or v < lo[i]:
                lo[i] = v
            if i not in hi or v > hi[i]:
                hi[i] = v
        for i in pidx:
            v = val(r, i)
            if v is not None and v > pmax[i]:
                pmax[i] = v
    return flagged, len(rows)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    flagged, total = run(sys.argv[1])
    print(f"Flagged {len(flagged)} of {total} methods as likely worst offenders "
          "(predicted long method / feature envy, using only earlier arrivals).")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
