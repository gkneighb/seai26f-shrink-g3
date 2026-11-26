import sys
import json
from ask1 import load, to_num, score_rows
from ask2 import input_columns

BAD_FRAC = 0.25
MAX_FACTORS = 6
MIN_GAIN = 0.1


def split_rows(header, data):
    candidates = list(range(len(data)))
    gi, vals, scores = score_rows(header, data, candidates)
    order = sorted(scores, key=lambda r: (-scores[r], r))
    nbad = max(1, int(round(len(order) * BAD_FRAC)))
    bad = set(order[:nbad])
    good = set(order[nbad:])
    return bad, good


def endpoints(values):
    d = sorted(set(values))
    if len(d) <= 12:
        return d
    pts = []
    for k in range(11):
        pts.append(d[int(k * (len(d) - 1) / 10)])
    return sorted(set(pts))


def best_for_column(header, data, i, bad, good):
    name = header[i]
    numeric = name[0].isupper()
    nb, ng = len(bad), len(good)
    if nb == 0 or ng == 0:
        return None
    best = None
    if numeric:
        vb = {r: to_num(data[r][i]) for r in bad if i < len(data[r])}
        vg = {r: to_num(data[r][i]) for r in good if i < len(data[r])}
        vb = [v for v in vb.values() if v is not None]
        vg = [v for v in vg.values() if v is not None]
        if not vb or not vg:
            return None
        ep = endpoints(vb + vg)
        for a in range(len(ep)):
            for b in range(a, len(ep)):
                lo, hi = ep[a], ep[b]
                if a == 0 and b == len(ep) - 1:
                    continue
                pb = sum(1 for v in vb if lo <= v <= hi) / nb
                pg = sum(1 for v in vg if lo <= v <= hi) / ng
                gain = pb - pg
                if best is None or gain > best[0]:
                    best = (gain, lo, hi, pb, pg)
        if best is None:
            return None
        gain, lo, hi, pb, pg = best
        if lo == hi:
            f = {"column": name, "value": lo}
        else:
            f = {"column": name, "lo": lo, "hi": hi}
        return gain, f, pb, pg
    else:
        sb = [data[r][i] for r in bad if i < len(data[r]) and data[r][i] not in ("?", "")]
        sg = [data[r][i] for r in good if i < len(data[r]) and data[r][i] not in ("?", "")]
        if not sb or not sg:
            return None
        for v in set(sb + sg):
            pb = sb.count(v) / nb
            pg = sg.count(v) / ng
            gain = pb - pg
            if best is None or gain > best[0]:
                best = (gain, v, pb, pg)
        gain, v, pb, pg = best
        return gain, {"column": name, "value": v}, pb, pg


def analyse(header, data):
    bad, good = split_rows(header, data)
    results = []
    for i in input_columns(header):
        r = best_for_column(header, data, i, bad, good)
        if r and r[0] >= MIN_GAIN:
            results.append(r)
    results.sort(key=lambda x: -x[0])
    return bad, good, results[:MAX_FACTORS]


def describe(f):
    if "value" in f:
        return "%s = %s" % (f["column"], f["value"])
    return "%s in [%s, %s]" % (f["column"], f["lo"], f["hi"])


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    bad, good, results = analyse(header, data)
    print("Bad plans = worst quarter by combined distance from ideal on "
          "effort, months, defects and risk (%d bad, %d others)." % (len(bad), len(good)))
    print("Features most common in bad plans compared with the rest:")
    for gain, f, pb, pg in results:
        print("  %s: in %.0f%% of bad plans vs %.0f%% of others"
              % (describe(f), 100 * pb, 100 * pg))
    if not results:
        print("  no clear common factor found")
    print("RESULT " + json.dumps({"factors": [r[1] for r in results]}))


if __name__ == "__main__":
    main()
