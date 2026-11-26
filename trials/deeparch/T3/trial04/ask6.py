import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def roles(header):
    goal = None
    feats = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            if goal is None:
                goal = i
            continue
        feats.append(i)
    return goal, feats


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def build_model(header, rows, goal, feats):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import OneHotEncoder
    X = [[r[i] for i in feats] for r in rows]
    y = [num(r[goal]) for r in rows]
    idx = [k for k, v in enumerate(y) if v is not None]
    enc = OneHotEncoder(handle_unknown="ignore")
    enc.fit(X)
    m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    m.fit(enc.transform([X[k] for k in idx]), [y[k] for k in idx])
    return enc, m


def analyse(path, a, b):
    header, rows = load(path)
    goal, feats = roles(header)
    gname = header[goal]
    minimise = gname.endswith("-")
    ra, rb = rows[a], rows[b]
    enc, m = build_model(header, rows, goal, feats)

    def pred(r):
        x = [[r[i] for i in feats]]
        return float(m.predict(enc.transform(x))[0])

    pa, pb = pred(ra), pred(rb)
    ga, gb = num(ra[goal]), num(rb[goal])
    if ga is not None and gb is not None and ga != gb:
        a_better = (ga < gb) if minimise else (ga > gb)
    else:
        a_better = (pa <= pb) if minimise else (pa >= pb)
    win, lose = (ra, rb) if a_better else (rb, ra)
    base = pred(lose)
    contribs = []
    for i in feats:
        if win[i] == lose[i]:
            continue
        r = list(lose)
        r[i] = win[i]
        d = pred(r) - base
        gain = -d if minimise else d  # positive = helps the winner
        contribs.append((gain, i))
    contribs.sort(reverse=True)
    chosen = [c for c in contribs if c[0] > 0][:3]
    if not chosen:
        chosen = contribs[:1]

    print("Comparison of row %d (a) and row %d (b), goal: %s (%s)"
          % (a, b, gname, "lower is better" if minimise else "higher is better"))
    print("Actual %s: a=%s, b=%s" % (gname, ra[goal], rb[goal]))
    print("Model-estimated %s: a=%.4f, b=%.4f" % (gname, pa, pb))
    print("Launch row %s (%s)." % ("a" if a_better else "b", a if a_better else b))
    print("Settings that explain the difference (model-estimated effect of "
          "switching the other config to the chosen config's value):")
    for gain, i in chosen:
        print("  %s: a=%s, b=%s (estimated effect on bill: %.4f)"
              % (header[i], ra[i], rb[i], -gain if minimise else gain))
    reasons = [{"column": header[i], "a": ra[i], "b": rb[i]} for _, i in chosen]
    res = {"better": "a" if a_better else "b", "reasons": reasons}
    print("RESULT " + json.dumps(res))


def main():
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        return
    analyse(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))


if __name__ == "__main__":
    main()
