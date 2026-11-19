"""score.py: what each ask must print, the file each ask is run on, and a
0..1 quality per step. Scored against the data, never against a reference
solution of the skill (BUILD-INSTRUCTIONS.md, step 4). harness/stats.py is
the course's `same`, a measuring tool; certify is scored with it.

Every script ends with a line `RESULT {json}`. Per step:
  ran      exit code 0 (recorded by the caller)
  valid    the last RESULT line parses as JSON and has the fields the ask needs
  quality  0..1, below

"Best" belongs to the scorer. Each goal is normalised 0..1 over the data; a
row's distance to best is its distance from the ideal point (1 for a goal to
maximise, 0 for one to minimise), root mean square over the goals.

Ranks are tie-aware everywhere. A row's rank is the number of rows strictly
better than it, so every row tied for best has rank 0. The best quarter is
every row with fewer than n//4 rows strictly better; the worst quarter is
every row with fewer than n//4 rows strictly worse. A tied group is in or
out as a whole. When one row must be taken from a tied group, it is drawn at
random with the trial's seed.

The harness prepares the input. For each (domain, trial number, step) it
writes the csv the script is run on (goals hidden for guess, a coin column
for certify, a shuffled order for flow, planted rows for spot) and chooses
any row numbers the ask needs (justify, fix). Both come from a fixed seed, so
the same trial number gives the same file and rows on any machine. Row
numbers reach the script as command-line arguments; they are never in a
prompt or in a saved script.

Train and test. Each (domain, trial number) has one test set: TEST_SHARE of
the rows, drawn once and shared by every treatment and every step. No script
is ever shown a test row's goals. Guess is given the test rows with their
goals hidden; every other skill is given the training rows only, so the row
numbers a script prints count the training rows in file order. Four skills
are scored on rows the script never saw: guess (its error on the test rows),
blame (the lift of its factors among the test rows), fix (judged by the
nearest test rows) and certify (the truth is taken over all rows). Flow,
choose, race and spot already hide what they are scored on, and remember and
justify make no prediction; those six are scored on the training rows.
"""
import bisect, csv, functools, hashlib, json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from stats import same  # noqa: E402  the course's same (Cohen + Cliff's + KS)

SKILLS = ["remember", "guess", "certify", "flow", "blame", "justify", "choose", "fix", "spot", "race"]
DATA = {"smells": "data/smells.csv", "deeparch": "data/deeparch.csv", "xomo": "data/xomo.csv"}

BUDGET = 12        # labels for choose and race, all three domains
N_BEST = 5         # remember: rows asked for
TEST_SHARE = 0.2   # the share of the rows held out as the test set, one set per (domain, trial)
N_PLANTED = 5      # spot: rows planted, and rows asked for
N_ODD = 8          # spot, smells: inputs of a planted row that are set far out of range
N_FACTORS = 6      # blame: factors scored
N_NEAR = 5         # fix: real rows that judge a proposed change
FIX_TOL = 0.05     # fix: a number matches a changed value within this share of the column's spread
QUOTE_TOL = 0.01   # justify, blame, fix: a quoted number matches within 1%
SEED = "seai26f-shrink-g3"

# certify: the split the client names. goals=None means all the goals.
SPLITS = {
    "smells": dict(col="LOC_method", op=">", val=50, goals=None,
                   words="LOC_method is above 50"),
    "deeparch": dict(col="batch_size", op="==", val=1, goals=None,
                     words="batch_size is 1"),
    "xomo": dict(col="SCED", op=">median", val=None, goals=["RISKS-"],
                 words="SCED is above its median value"),
}

# blame: which end of the ranking the client asks about.
BLAME_SIDE = {"smells": "best", "deeparch": "worst", "xomo": "worst"}

# fix: the row handed over, the ask's own target, and the words that state it.
FIX = {
    "smells": dict(row="best", goals=["Is_LM+", "Is_FE+"], target="zero",
                   words="Un-flagged means Is_LM+ and Is_FE+ would both be 0."),
    "deeparch": dict(row="worst", goals=["Aws-theano-"], target="median",
                     words="Typical means the median Aws-theano- over all rows."),
    "xomo": dict(row="worst", goals=["RISKS-"], target="quarter",
                 words="The riskiest quarter is the quarter of rows with the highest RISKS-."),
}

ROWS_NOTE = ("Rows are numbered from 0 in the order they appear in the csv file the script is "
             "given (the header line is not a row).")


def output_note(domain, skill):
    """What to print. No words about method: the ask says what, this says the format."""
    sp = SPLITS[domain]
    judged = f", judged on {' and '.join(sp['goals'])} only" if sp["goals"] else ""
    body = {
        "remember": (f'RESULT {{"best": [{N_BEST} row numbers]}}: the {N_BEST} rows that best answer the client, '
                     "best first."),
        "guess": ("When the harness runs this script, some rows have '?' in every goal column; those are the "
                  "cases the client wants guessed. "
                  'RESULT {"guesses": {"<row number>": {"<goal column>": <number>, ...}, ...}} '
                  "with an entry for every row whose goals are '?'."),
        "certify": (f"The question is about the rows where {sp['words']}, against all other rows{judged}. The "
                    "file the harness runs this script on also has an extra column, coin, holding heads or "
                    "tails at random; answer the same question for coin = heads against coin = tails, as a "
                    'check. RESULT {"named": "SAME" or "DIFFERENT", "coin": "SAME" or "DIFFERENT"}, where '
                    "DIFFERENT means the two groups really differ and SAME means any gap is noise."),
        "flow": ("The harness runs this script on the rows in a fixed shuffled order. Treat them as arriving "
                 "one at a time, in file order. Flag each arriving row you judge will rank among the best "
                 "quarter of all rows, deciding before you see its goals; you may use everything about the "
                 "rows that arrived before it, their goals included, and nothing about later rows. "
                 'RESULT {"flagged": [row numbers]}: every row you flagged when it arrived.'),
        "blame": (f'RESULT {{"factors": [...]}}: up to {N_FACTORS} factors, most important first, each either '
                  '{"column": name, "value": v} for one value of a column, or '
                  '{"column": name, "lo": a, "hi": b} for the numbers from a to b inclusive.'),
        "justify": ("Two row numbers follow the csv file name on the command line: row a, then row b. They "
                    "are the two the client is asking about. "
                    'RESULT {"better": "a" or "b", "reasons": [{"column": name, "a": value in row a, '
                    '"b": value in row b}, ...]}, every value quoted exactly as it appears in the data.'),
        "choose": (f"Treat the goal columns as hidden: looking at a row's goal values costs money, and you may "
                   f"look at the goals of no more than {BUDGET} rows. "
                   'RESULT {"labelled": [every row number whose goals you looked at], '
                   '"picks": [the row numbers you recommend, best first]}.'),
        "fix": ("One row number follows the csv file name on the command line: the row the client is asking "
                f"about. {FIX[domain]['words']} "
                'RESULT {"changes": {"<input column>": new value, ...}}: the smallest change you recommend, '
                "to input columns only."),
        "spot": f'RESULT {{"strange": [the {N_PLANTED} strangest row numbers, strangest first]}}.',
        "race": (f"Compare three ways of choosing: your own picker (looking at the goals of at most {BUDGET} "
                 f"rows), {BUDGET} rows picked at random, and the true best row. "
                 'RESULT {"ranks": {"picker": int, "random": int, "best": int}, "pick": the row number your '
                 "picker chose}, where rank 0 is best and two ways you cannot tell apart share a rank."),
    }[skill]
    return ("Print whatever answers the client. Then, as the very last line of output, print RESULT "
            "followed by one JSON object on the same line. " + ROWS_NOTE + " " + body)


# ------------------------------------------------------------------ data

def read(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], [r for r in rows[1:] if r]


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(header); w.writerows(rows)


@functools.lru_cache(maxsize=None)
def _load(domain):
    return read(os.path.join(ROOT, DATA[domain]))


def load(domain):
    """(header, rows) of the working data file; rows are fresh lists."""
    header, rows = _load(domain)
    return list(header), [list(r) for r in rows]


def goal_ix(header):
    return [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]


def input_ix(header):
    """Input columns: not a goal, and not ignored (a trailing capital X)."""
    g = set(goal_ix(header))
    return [i for i, h in enumerate(header) if i not in g and not h.endswith("X")]


def is_num(name):
    return name[:1].isupper()


def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def d2h(header, rows, goals=None):
    """Distance to best for every row (0 is best), from the goal columns (or the named ones)."""
    gs = [i for i in goal_ix(header) if goals is None or header[i] in goals]
    lo = {i: min(num(r[i]) for r in rows) for i in gs}
    hi = {i: max(num(r[i]) for r in rows) for i in gs}
    out = []
    for r in rows:
        s = 0
        for i in gs:
            v = (num(r[i]) - lo[i]) / (hi[i] - lo[i] + 1e-32)
            s += ((1 - v) if header[i].endswith("+") else v) ** 2
        out.append(round(math.sqrt(s / len(gs)), 12))
    return out


def better(d):
    """For every row, how many rows are strictly better (a smaller distance)."""
    s = sorted(d)
    return [bisect.bisect_left(s, x) for x in d]


def worse(d):
    """For every row, how many rows are strictly worse."""
    s = sorted(d)
    return [len(s) - bisect.bisect_right(s, x) for x in d]


def best_quarter(d):
    return {i for i, k in enumerate(better(d)) if k < len(d) // 4}


def worst_quarter(d):
    return {i for i, k in enumerate(worse(d)) if k < len(d) // 4}


def pick_quality(d, row):
    """1 for a row tied for best, falling to 0 at half-way down the ranking and below."""
    return max(0.0, 1 - 2 * better(d)[row] / max(1, len(d) - 1))


def tied(d, which):
    """Row numbers tied for 'best', 'worst' or 'middle' (the group holding the median row)."""
    order = sorted(range(len(d)), key=lambda i: d[i])
    at = {"best": order[0], "worst": order[-1], "middle": order[len(d) // 2]}[which]
    return [i for i in range(len(d)) if d[i] == d[at]]


def rng(domain, trial, step):
    return random.Random(f"{SEED}/{domain}/{trial}/{step}")


@functools.lru_cache(maxsize=None)
def split(domain, trial):
    """(train, test): row numbers in the working data file, each sorted. One test set per (domain, trial),
    the same for every treatment and every step."""
    n = len(_load(domain)[1])
    test = sorted(random.Random(f"{SEED}/{domain}/{trial}/split").sample(range(n), round(TEST_SHARE * n)))
    hid = set(test)
    return tuple(i for i in range(n) if i not in hid), tuple(test)


def seen(domain, trial):
    """(header, rows) a script is shown for every skill but guess: the training rows, in data order.
    Row number j in the prepared file is training row j (flow: after the file's own shuffle)."""
    header, rows = _load(domain)
    return header, [rows[i] for i in split(domain, trial)[0]]


def random_baseline(domain, sims=5000):
    """Mean pick quality of the best of BUDGET rows drawn at random: what choose and race must beat."""
    header, rows = _load(domain)
    q = [max(0.0, 1 - 2 * k / max(1, len(rows) - 1)) for k in better(d2h(header, rows))]
    r = random.Random(f"{SEED}/baseline/{domain}")
    return sum(max(r.sample(q, BUDGET)) for _ in range(sims)) / sims


def prepare(domain, skill, trial, step, outdir):
    """Write outdir/data.csv, the file this ask is run on. Return the key the
    scorer needs; key["args"] holds the row numbers to pass on the command line."""
    header, full = load(domain)
    train, test = split(domain, trial)
    r = rng(domain, trial, step)
    key = dict(domain=domain, skill=skill, trial=trial, step=step, args=[])
    rows = full if skill == "guess" else [full[i] for i in train]       # what this script is shown
    out_header, out = header, rows
    if skill == "guess":
        for i in test:
            for g in goal_ix(header): out[i][g] = "?"
        key.update(hidden=list(test))
    elif skill == "certify":
        coin = [r.choice(["heads", "tails"]) for _ in full]           # one flip per data row; the file shows the training rows'
        out_header, out = header + ["coin"], [x + [coin[i]] for x, i in zip(rows, train)]
        key.update(coin=coin)
    elif skill == "flow":
        perm = list(range(len(rows))); r.shuffle(perm)
        out = [rows[i] for i in perm]
        key.update(perm=perm)                    # file row j is data row perm[j]
    elif skill == "justify":
        d = d2h(header, rows)
        a, b = r.choice(tied(d, "best")), r.choice(tied(d, "middle"))
        key.update(a=a, b=b, args=[a, b])
    elif skill == "fix":
        row = r.choice(tied(d2h(header, rows), FIX[domain]["row"]))
        key.update(row=row, args=[row])
    elif skill == "spot":
        if domain == "smells":                   # odd settings: a real row with N_ODD inputs far out of range
            cols = {i: [num(x[i]) for x in rows] for i in input_ix(header) if is_num(header[i])}
            live = sorted(i for i, v in cols.items() if max(v) > min(v))
            planted = []
            for _ in range(N_PLANTED):
                new = list(rows[r.randrange(len(rows))])
                for i in r.sample(live, N_ODD):  # one to two spreads above the column's largest value
                    lo, hi = min(cols[i]), max(cols[i])
                    v = hi + (hi - lo) * r.uniform(1, 2)
                    new[i] = str(int(round(v))) if all(c == int(c) for c in cols[i]) else f"{v:.4f}"
                planted.append(new)
            at = sorted(r.sample(range(len(rows) + N_PLANTED), N_PLANTED))
            src, pl = iter(rows), iter(planted)
            out = [next(pl) if j in at else next(src) for j in range(len(rows) + N_PLANTED)]
        else:                                    # outcomes that do not fit: goals from the far end
            d = d2h(header, rows)
            ends = [sorted(best_quarter(d)), sorted(worst_quarter(d))]
            at = []
            while len(at) < N_PLANTED:
                side = r.randrange(2)
                i, j = r.choice(ends[side]), r.choice(ends[1 - side])
                if i in at: continue
                for g in goal_ix(header): out[i][g] = seen(domain, trial)[1][j][g]
                at.append(i)
            at.sort()
        key.update(planted=at, n=len(out))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "data.csv")
    write(path, out_header, out)
    key["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return key


# ------------------------------------------------------------------ scoring

def result(out):
    """The JSON object on the last line that starts with RESULT, or None."""
    for line in reversed(out.splitlines()):
        if line.startswith("RESULT"):
            try:
                v = json.loads(line[len("RESULT"):].strip())
                return v if isinstance(v, dict) else None
            except ValueError:
                return None
    return None


def ints(xs, n):
    """Row numbers in 0..n-1, or None if any is not one."""
    if not isinstance(xs, list): return None
    out = []
    for x in xs:
        if isinstance(x, bool) or not isinstance(x, (int, float, str)): return None
        try: v = int(x)
        except ValueError: return None
        if str(v) != str(x).strip() and v != x: return None
        if not 0 <= v < n: return None
        out.append(v)
    return out


def close(quoted, actual):
    a, b = num(quoted), num(actual)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-6 + QUOTE_TOL * abs(b)
    return str(quoted).strip() == str(actual).strip()


def score(domain, skill, out, key):
    """{valid, quality, note} for one step's output."""
    res = result(out)
    if res is None:
        return dict(valid=False, quality=0.0, note="no RESULT line that parses")
    try:
        q, note, *detail = SCORERS[skill](domain, res, key)
    except Exception as e:                       # a malformed RESULT is invalid, never a harness crash
        return dict(valid=False, quality=0.0, note=f"bad RESULT: {type(e).__name__}: {e}"[:200])
    if q is None:
        return dict(valid=False, quality=0.0, note=note)
    return dict(valid=True, quality=round(max(0.0, min(1.0, q)), 4), note=note, **(detail[0] if detail else {}))


def s_remember(domain, res, key):
    header, rows = seen(domain, key["trial"])
    best = ints(res.get("best"), len(rows))
    if not best: return None, "best: not a list of row numbers"
    d = d2h(header, rows)
    five = list(dict.fromkeys(best))[:N_BEST]    # a repeated row counts once; a missing one scores 0
    return sum(pick_quality(d, i) for i in five) / N_BEST, f"{len(five)} rows"


def s_guess(domain, res, key):
    """Also returns, for every hidden row in key["hidden"] order, the error of the guess and of guessing the
    mean: the absolute error as a share of the goal's spread, averaged over the goals. These are the
    per-row numbers `same` can compare between treatments; the quality does not use them.
    row_mre and mean_mre are the same two lists in the lecturer's measure, |guess - actual| / |actual|,
    averaged over the goals. They are None where a goal's actual value is ever 0 (smells: yes/no goals)."""
    header, rows = _load(domain)
    g = res.get("guesses")
    if not isinstance(g, dict): return None, "guesses: not an object"
    gs, hidden = goal_ix(header), key["hidden"]
    seen = [i for i in range(len(rows)) if i not in set(hidden)]
    qs, row_err, row_base = [], [0.0] * len(hidden), [0.0] * len(hidden)
    mre, mre_base = [0.0] * len(hidden), [0.0] * len(hidden)
    defined = all(num(r[c]) != 0 for r in rows for c in gs)          # a relative error needs a non-zero actual
    for c in gs:
        mean = sum(num(rows[i][c]) for i in seen) / len(seen)
        vals = [num(r[c]) for r in rows]
        spread = (max(vals) - min(vals)) or 1.0
        err = base = 0.0
        for k, i in enumerate(hidden):
            truth = num(rows[i][c])
            p = g.get(str(i))
            p = num(p.get(header[c])) if isinstance(p, dict) else None
            e, b = abs((p if p is not None else mean) - truth), abs(mean - truth)   # no guess: scored as the mean
            err += e; base += b
            row_err[k] += e / spread / len(gs); row_base[k] += b / spread / len(gs)
            if defined: mre[k] += e / abs(truth) / len(gs); mre_base[k] += b / abs(truth) / len(gs)
        qs.append(max(0.0, 1 - err / base) if base else 0.0)
    return (sum(qs) / len(qs), f"{len(g)} guesses for {len(hidden)} hidden rows",
            dict(row_errors=[round(x, 6) for x in row_err], mean_errors=[round(x, 6) for x in row_base],
                 row_mre=[round(x, 6) for x in mre] if defined else None,
                 mean_mre=[round(x, 6) for x in mre_base] if defined else None))


def split_mask(domain):
    header, rows = _load(domain)
    sp = SPLITS[domain]
    xs = [num(r[header.index(sp["col"])]) for r in rows]
    if sp["op"] == ">": return [x > sp["val"] for x in xs]
    if sp["op"] == "==": return [x == sp["val"] for x in xs]
    s = sorted(xs)                               # ">median"
    med = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
    return [x > med for x in xs]


def s_certify(domain, res, key):
    header, rows = _load(domain)
    a, b = res.get("named"), res.get("coin")
    if a not in ("SAME", "DIFFERENT") or b not in ("SAME", "DIFFERENT"):
        return None, "named/coin: not SAME or DIFFERENT"
    d = d2h(header, rows, SPLITS[domain]["goals"])
    def truth(mask):
        xs = sorted(x for x, m in zip(d, mask) if m)
        ys = sorted(x for x, m in zip(d, mask) if not m)
        return "SAME" if (not xs or not ys or same(xs, ys)) else "DIFFERENT"
    want = (truth(split_mask(domain)), truth([k == "heads" for k in key["coin"]]))
    return ((a == want[0]) + (b == want[1])) / 2, f"truth named {want[0]}, coin {want[1]}"


def s_flow(domain, res, key):
    header, rows = seen(domain, key["trial"])
    flagged = ints(res.get("flagged"), len(rows))
    if flagged is None: return None, "flagged: not a list of row numbers"
    good = best_quarter(d2h(header, rows))
    got = {key["perm"][j] for j in flagged}
    tp = len(got & good)
    if not got or not tp: return 0.0, f"{len(got)} flagged"
    p, r = tp / len(got), tp / len(good)
    return 2 * p * r / (p + r), f"{len(got)} flagged, {len(good)} in the best quarter"


def s_blame(domain, res, key):
    header, rows = _load(domain)
    fs = res.get("factors")
    if not isinstance(fs, list) or not all(isinstance(f, dict) and "column" in f for f in fs):
        return None, "factors: not a list of {column, ...}"
    d = d2h(header, rows)
    side = BLAME_SIDE[domain]
    test = split(domain, key["trial"])[1]        # the factors were found on the training rows; score them here
    group = (best_quarter(d) if side == "best" else worst_quarter(d)) & set(test)
    base = len(group) / len(test)
    if not 0 < base < 1: return 0.0, f"{len(fs)} factors, {side} quarter: no test row to tell apart"
    scores = []
    for f in fs[:N_FACTORS]:
        if f["column"] not in header: scores.append(0.0); continue
        c = header.index(f["column"])
        if "value" in f:
            hit = [i for i in test if close(f["value"], rows[i][c])]
        else:
            lo, hi = num(f.get("lo")), num(f.get("hi"))
            if lo is None or hi is None: scores.append(0.0); continue
            hit = [i for i in test if num(rows[i][c]) is not None and lo <= num(rows[i][c]) <= hi]
        if not hit: scores.append(0.0); continue
        lift = (len(set(hit) & group) / len(hit)) / base
        scores.append(max(0.0, min(1.0, (lift - 1) / (1 / base - 1))))
    return (sum(scores) / len(scores) if scores else 0.0), f"{len(fs)} factors, {side} quarter, on {len(test)} test rows"


def s_justify(domain, res, key):
    header, rows = seen(domain, key["trial"])
    reasons = res.get("reasons")
    if res.get("better") not in ("a", "b") or not isinstance(reasons, list):
        return None, "better or reasons missing"
    a, b = key["a"], key["b"]
    d = d2h(header, rows)
    verdict = 1.0 if d[a] == d[b] else float((res["better"] == "a") == (d[a] < d[b]))
    ok_col = ok_val = 0
    for x in reasons:
        if isinstance(x, dict) and x.get("column") in header:
            ok_col += 1
            c = header.index(x["column"])
            ok_val += close(x.get("a"), rows[a][c]) and close(x.get("b"), rows[b][c])
    n = max(1, len(reasons))
    return (ok_col / n + ok_val / n + verdict) / 3, f"{len(reasons)} reasons"


def s_choose(domain, res, key):
    header, rows = seen(domain, key["trial"])
    lab = ints(res.get("labelled"), len(rows))
    picks = ints(res.get("picks"), len(rows))
    if lab is None or not picks: return None, "labelled/picks: not lists of row numbers"
    if len(set(lab)) > BUDGET: return 0.0, f"over budget: {len(set(lab))} labels"
    return pick_quality(d2h(header, rows), picks[0]), f"{len(set(lab))} labels"


def fix_measure(domain, trial):
    """(per-row badness for every data row, target): the gap a fix must close is badness - target. The
    target is read off the training rows, the rows the ask's own words are about."""
    header, rows = _load(domain)
    fx = FIX[domain]
    cols = [header.index(g) for g in fx["goals"]]
    bad = [sum(num(r[c]) for c in cols) / len(cols) for r in rows]
    if fx["target"] == "zero": return bad, 0.0
    s = sorted(bad[i] for i in split(domain, trial)[0])
    if fx["target"] == "median":
        return bad, (s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2)
    return bad, s[len(s) - len(s) // 4]          # "quarter": the lowest value in the top quarter


def s_fix(domain, res, key):
    header, rows = _load(domain)
    ch = res.get("changes")
    if not isinstance(ch, dict): return None, "changes missing"
    train, test = split(domain, key["trial"])
    row, xs = train[key["row"]], input_ix(header)             # key["row"] counts the training rows, as the file does
    ch = {header.index(k): v for k, v in ch.items() if k in header and header.index(k) in xs}
    if not ch: return 0.0, "no input column changed"
    bad, target = fix_measure(domain, key["trial"])
    gap = bad[row] - target
    if gap <= 0: return 1.0, "the row already meets the target"
    span = {}
    for i in xs:
        vals = [num(r[i]) for r in rows]
        span[i] = (max(vals) - min(vals)) if is_num(header[i]) and None not in vals else None
    def matches(r):
        for i, v in ch.items():
            if span[i] is not None and num(v) is not None:
                if abs(num(r[i]) - num(v)) > FIX_TOL * span[i] + 1e-9: return False
            elif not close(v, r[i]): return False
        return True
    edited = list(rows[row])
    for i, v in ch.items(): edited[i] = v
    def far(r):                                  # the scorer's own measure of "nearest", over the inputs
        s = 0
        for i in xs:
            if span[i] is not None:
                s += ((num(r[i]) - num(edited[i])) / (span[i] + 1e-32)) ** 2 if num(edited[i]) is not None else 1
            else:
                s += not close(edited[i], r[i])
        return s
    cands = [j for j in test if matches(rows[j])]             # judged by rows the script never saw
    if not cands: return 0.0, "no test row has the changed values"
    near = sorted(cands, key=lambda j: (far(rows[j]), j))[:N_NEAR]
    after = sum(bad[j] for j in near) / len(near)
    return max(0.0, min(1.0, (bad[row] - after) / gap)), f"{len(ch)} columns changed"


def s_spot(domain, res, key):
    strange = ints(res.get("strange"), key["n"])
    if not strange: return None, "strange: not a list of row numbers"
    return len(set(strange[:N_PLANTED]) & set(key["planted"])) / N_PLANTED, f"{len(strange)} rows"


def s_race(domain, res, key):
    header, rows = seen(domain, key["trial"])
    rk = res.get("ranks")
    pick = ints([res.get("pick")], len(rows))
    if not isinstance(rk, dict) or not all(isinstance(rk.get(k), (int, float)) and not isinstance(rk.get(k), bool)
                                           for k in ("picker", "random", "best")) or pick is None:
        return None, "ranks {picker, random, best} or pick missing"
    if rk["best"] > min(rk["picker"], rk["random"]):
        return 0.0, "the true best does not rank first"
    return pick_quality(d2h(header, rows), pick[0]), "the true best ranks first"


SCORERS = dict(remember=s_remember, guess=s_guess, certify=s_certify, flow=s_flow, blame=s_blame,
               justify=s_justify, choose=s_choose, fix=s_fix, spot=s_spot, race=s_race)
