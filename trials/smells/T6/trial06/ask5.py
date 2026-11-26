import sys
import json
import ezr


def load(path):
    return list(ezr.csv(path))


def gini(p):
    return 2 * p * (1 - p)


def gain(n_in, s_in, n_out, s_out):
    n = n_in + n_out
    if n_in == 0 or n_out == 0:
        return 0.0
    base = gini((s_in + s_out) / n)
    return base - (n_in / n * gini(s_in / n_in) + n_out / n * gini(s_out / n_out))


def best_for_column(vals, ys):
    """vals: list of cells (no '?'), ys: 0/1 smell flags. Return (gain, factor, rate_in)."""
    n = len(vals)
    tot_s = sum(ys)
    uniq = sorted(set(vals), key=lambda v: (isinstance(v, str), v))
    best = None
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in uniq)
    if not numeric or len(uniq) <= 2:
        for u in uniq:
            ni = sum(1 for v in vals if v == u)
            si = sum(y for v, y in zip(vals, ys) if v == u)
            g = gain(ni, si, n - ni, tot_s - si)
            if ni and si / ni > (tot_s - si) / max(1, n - ni) and (best is None or g > best[0]):
                best = (g, {"value": u}, si / ni)
        return best
    if len(uniq) > 40:
        cands = sorted(set(uniq[int(len(uniq) * q / 40)] for q in range(1, 40)))
    else:
        cands = uniq[:-1]
    pairs = sorted(zip(vals, ys), key=lambda p: p[0])
    lo_v, hi_v = uniq[0], uniq[-1]
    for t in cands:
        ni = si = 0
        for v, y in pairs:
            if v <= t:
                ni += 1
                si += y
            else:
                break
        no, so = n - ni, tot_s - si
        if ni == 0 or no == 0:
            continue
        g = gain(ni, si, no, so)
        nxt = min(v for v in uniq if v > t)
        if si / ni >= so / no:
            f, r = {"lo": lo_v, "hi": t}, si / ni
        else:
            f, r = {"lo": nxt, "hi": hi_v}, so / no
        if best is None or g > best[0]:
            best = (g, f, r)
    return best


def analyse(header, rows):
    goals = [i for i, n in enumerate(header) if n in ("Is_LM+", "Is_FE+")]
    gset = set(goals)
    flags = []
    for r in rows:
        flags.append(1 if any(r[g] == 1 or r[g] is True for g in goals) else 0)
    out = []
    for at, name in enumerate(header):
        if at in gset or name.endswith("X") or name.endswith(("+", "-")):
            continue
        idx = [i for i, r in enumerate(rows) if r[at] != "?"]
        if len(idx) < 4:
            continue
        b = best_for_column([rows[i][at] for i in idx], [flags[i] for i in idx])
        if b and b[0] > 0:
            f = {"column": name}
            f.update(b[1])
            out.append((b[0], f, b[2]))
    out.sort(key=lambda x: -x[0])
    return out[:6], sum(flags), len(rows)


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    top, nsmell, n = analyse(header, rows)
    print("%d of %d methods are smelly (Is_LM+ or Is_FE+)." % (nsmell, n))
    print("Metrics that best separate smelly methods:")
    factors = []
    for g, f, r in top:
        if "value" in f:
            desc = "%s == %s" % (f["column"], f["value"])
        else:
            desc = "%s in [%s, %s]" % (f["column"], f["lo"], f["hi"])
        print("  %s  (smell rate there %.2f, gain %.4f)" % (desc, r, g))
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
