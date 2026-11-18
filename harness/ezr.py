"""ezr.py: the course's ezr.lua, ported straight to Python.

ezr.lua and ezr-lib.lua are (c) 2026 Tim Menzies <timm@ieee.org>,
MIT license. This file ports ezr.lua, and the parts of ezr-lib.lua
that it uses, one function at a time. Names, arguments, comments
and algorithms are the Lua's. Given the same seed and the same data
it draws the same random numbers in the same order and returns the
same answers as the Lua (harness/check_ezr.py compares the two).

What Python forced:
  - Positions count from 0: a column's `at`, a row's cells, list
    indexes. (rand(n) still returns an int in 1..n.)
  - In the Lua, NUM, SYM, COLS, TBL, NODE and TREE are the classes
    and Num, Sym, Cols, Tbl, Node and Tree are functions that build
    them. Here each pair is one Python class, named Num, Sym, Col,
    Cols, Tbl, Node, Tree and The, so `isinstance(c, Num)` works;
    the Lua's upper-case names are kept as other names for the same
    classes. `new(kl, **fields)` is the Lua's `new`. Tree takes one
    more argument, `lvl`, its depth. A class's methods sit together
    in its body; the Lua groups them by topic.
  - A field the Lua leaves nil is None here.
  - The Lua's list verbs (new, iter, push, map, kap, slice, copy,
    sum, sorted) are Python built-ins, slices and comprehensions.
  - Where the Lua walks a dictionary with `pairs` (any order), this
    file walks it in insertion order.
  - csv(file) opens the path it is given. The Lua's data-folder
    search, command line, demo runner and repl are not ported.
  - `round` is `rounded`, so Python's own `round` is not hidden.
  - Lua divides by zero without complaint and Python does not, so
    NUM.add guards the one place where forgetting a value does so.

Not from the Lua: `budget` is 12 here (50 there), and `_override`
lets the settings be changed from outside this file.
"""
import json, math, os, re
from math import exp, floor, log, sqrt

help = """
ezr.py: multi-goal trees, XAI, active learning, optimization.
(c) 2026 Tim Menzies <timm@ieee.org>, MIT license.

A holdout score rig, and the stats that police it.

core options:
  round=2          decimals printed by show
  seed=1234567891  every random stream starts here

inference options:
  budget=12    acquire: max labels
  cap=1024     holdout: max rows kept
  check=5      holdout: test rows labelled
  few=128      sample size for cheap guesses
  keepf=0.66   acquire: pool kept per cull
  leaf=3       tree: min rows in one leaf
  maxd=4       tree: max depth
  more=4       acquire: labels per round
  p=2          minkowski coefficient
  stop=32      min rows before a split halts"""

huge = math.inf
TINY = 1e-32
UP   = "▲"
DOWN = "▼"

### make and feed ----------------------------------------------
# `Obj` builds an object, `thing` coerces one cell of text, `csv`
# streams a table off disk. The signature above each function is
# a reading aid, not a check: `list` is a Python list, `dict` a
# Python dict.

# `Obj` -- the parent of every class here: a bag of fields that
# prints itself with `show`.
class Obj:
  def __repr__(i): return show(i)

# `new(kl:class, **fields) -> kl`
# An object of class kl holding exactly these fields; kl's own
# constructor is not run.
def new(kl, **d):
  i = object.__new__(kl)
  i.__dict__.update(d)
  return i

# `thing(s:str) -> num|bool|str`
# String to number, bool, or string.
def thing(s):
  s = s.strip()
  if re.fullmatch(r"[+-]?\d+", s): return int(s)
  if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", s):
    return float(s)
  if re.fullmatch(r"[+-]?0[xX][0-9a-fA-F]+", s): return int(s, 16)
  return s == "True" or (s != "False" and s)

# `csv(file:str) -> iterator of rows`
# Stream rows of coerced cells.
def csv(file):
  with open(file, encoding="utf-8-sig") as f:   # strip any BOM
    for line in f:
      l = line.split("%")[0].strip()
      if l != "": yield [thing(s) for s in l.split(",")]

### settings ---------------------------------------------------
# One flat table of options, parsed out of the help string that
# documents them, so the manual and the defaults cannot drift
# apart.

# `The(s:str) -> The`
# Settings from the `k=v` words in a string; only the ones after
# whitespace.
class The(Obj):
  def __init__(i, s):
    i._help = s
    for k, v in re.findall(r"\s([A-Za-z][A-Za-z0-9]*)=(\S+)", " " + s):
      setattr(i, k, thing(v))

the = The(help)

# `_override()`   (not in the Lua)
# Replace settings from outside: JSON in $EZR_SETTINGS or, failing
# that, in ezr_settings.json beside this file. Unknown names are
# ignored.
def _override():
  s = os.environ.get("EZR_SETTINGS")
  if s is None:
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "ezr_settings.json")
    s = open(f).read() if os.path.exists(f) else "{}"
  for k, v in json.loads(s).items():
    if hasattr(the, k): setattr(the, k, v)

_override()

### ordering ---------------------------------------------------
# Sorting, done stably: ties keep their input order, so two runs
# on one seed print the same lines.

# `keysort(t:list, f:fun) -> list`
# Sort by f(v). Stable, so ties keep their input order.
def keysort(t, f): return sorted(t, key=f)

# `keys(t:dict, skip?:str) -> list`
# Sorted keys, dropping any that start with `skip`.
def keys(t, skip=None):
  return keysort([k for k in t
                  if not (skip and str(k)[:1] == skip)], str)

# `least() -> fun`
# Min-so-far reducer: call f([val,..]) to offer a candidate, f()
# to read the champion. The winner rides in the closure, so no
# list of candidates is ever built.
def least():
  lo = None
  def f(x=None):
    nonlocal lo
    if x and (lo is None or x[0] < lo[0]): lo = x
    return lo
  return f

### randomness -------------------------------------------------
# Own Park-Miller PRNG: exact doubles, so the same seed yields the
# same stream in Lua and in Python, on any machine.

# `Seed:int` -- state of the one generator in this system.
Seed = 1234567891

# `srand(n?:int)`
# Reseed with any integer; lands in 1..2^31-2.
def srand(n=None):
  global Seed
  Seed = floor(1234567891 if n is None else n) % 2147483647
  if Seed <= 0: Seed = Seed + 2147483646

# `rand(lo?:num, hi?:num) -> num`
# No args: a float in [0,1). One arg n: an int in 1..n.
# Two args: an int in lo..hi.
def rand(lo=None, hi=None):
  global Seed
  Seed = (16807 * Seed) % 2147483647
  x = Seed / 2147483647
  if lo is None: return x
  if hi is None: lo, hi = 1, lo
  return lo + floor(x * (hi - lo + 1))

# `shuffle(lst:list) -> list`
# Fisher-Yates; copies first, so the input survives.
def shuffle(lst):
  t = list(lst)
  for at in range(len(t), 1, -1):
    j = rand(at); t[at-1], t[j-1] = t[j-1], t[at-1]
  return t

# `some(lst:list, k:int) -> list`
# k items at random -- or all of them, if k is too big.
def some(lst, k): return shuffle(lst)[:max(k, 0)]

### rendering --------------------------------------------------
# One number format and one table format for the whole system.

# `rounded(v:num, n?:int) -> num`   (the Lua's `round`)
# Round to n (default `the.round`) places; a whole result comes
# back as an int.
def rounded(v, n=None):
  if v != v or abs(v) == huge: return v   # Python cannot floor these
  if v % 1 == 0: return floor(v)
  n = 10 ** (the.round if n is None else n)
  v = floor(v * n + 0.5) / n
  return floor(v) if v % 1 == 0 else v

# `show(x:any) -> str`
# Render anything. Lists print keyless, dictionaries and objects
# as ":k v" pairs, sorted.
def show(t):
  if isinstance(t, bool): return "true" if t else "false"
  if t is None: return "nil"
  if isinstance(t, (int, float)):
    t = rounded(t)
    return str(t) if isinstance(t, int) else "%.14g" % t
  if isinstance(t, (list, tuple)):
    return "{" + " ".join(show(v) for v in t) + "}"
  if isinstance(t, (dict, Obj)):
    d = t if isinstance(t, dict) else vars(t)
    return "{" + " ".join(sorted(
      ":%s %s" % (k, show(v)) for k, v in d.items()
      if str(k)[:1] != "_" and v is not None)) + "}"
  return str(t)

### columns ----------------------------------------------------
# Every column is a Num or a Sym, picked by the first letter of
# its name, and both answer the same five questions: add, mid,
# div, norm, dist. Nothing downstream asks which kind it is
# holding. Read `col` as "a Num or a Sym", `row` as "a list of
# cells, one per column".

# `Col(name:str, at:int) -> col`
# Column kind from the first letter: lowercase makes a Sym,
# uppercase a Num. Col is also the parent class of both, so
# `isinstance(c, Col)` is true of any column.
class Col(Obj):
  def __new__(kl, name=None, at=None):
    if kl is Col: kl = Sym if "a" <= name[:1] <= "z" else Num
    return object.__new__(kl)

# `Sym(name?:str, at?:int) -> Sym`
# Summary of a symbolic column: just the counts.
class Sym(Col):
  def __init__(i, name=None, at=None):
    i.at, i.name, i.n, i.has = at or 0, name or "", 0, {}

  # `Sym.add(v:any, inc?:int) -> any`
  # Update the symbol counts. `inc` can be -1, which forgets v.
  def add(i, v, inc=1):
    if v == "?": return v
    i.n = i.n + inc
    i.has[v] = inc + i.has.get(v, 0)
    if i.has[v] <= 0: del i.has[v]
    return v

  # `Sym.mid() -> any`
  # Center: the mode.
  def mid(i):
    hi, out = -1, None
    for k, n in i.has.items():
      if n > hi: hi, out = n, k
    return out

  # `Sym.div() -> num`
  # Diversity: entropy of the counts.
  def div(i):
    def f(n):
      p = n / i.n
      return -p * log(p) / log(2)
    return sum(f(n) for n in i.has.values())

  # `Sym.norm(v:any) -> any`
  # Syms have no cdf, so v comes back untouched.
  def norm(i, v): return v

  ## Columns test: does a cell fall on the "yes" side of a cut?
  ## An unknown cell says yes to everything, so no row is ever
  ## lost.

  # `Sym.holds(x:any, v:any) -> bool`
  # Symbols split by equality.
  def holds(i, x, v): return x == "?" or x == v

  ## Forgetting: summaries subtract as well as add, so a row can
  ## leave a table as cheaply as it arrived. That is what lets
  ## one pass over sorted data score every possible split (see
  ## `cuts`) without rebuilding anything.

  # `Sym - Sym -> Sym`
  # tot - v: a new Sym holding what is left of the counts.
  def __sub__(i, j):
    out = Sym(i.name, i.at)
    for k, v in i.has.items():
      n = v - j.has.get(k, 0)
      if n > 0: out.has[k] = n; out.n = out.n + n
    return out

  # `Sym.reset()` -- back to empty.
  def reset(i): i.n, i.has = 0, {}

  # `Sym.dist(a:any, b:any) -> num`
  # Gap between two symbols; 0..1.
  def dist(i, a, b):
    if a == "?" and b == "?": return 1
    return 1 if a != b else 0

  # `Sym.cuts(xy:list, tot:col, acc:fun, best:fun)`
  # One cut per key; each is offered to `best`.
  def cuts(c, xy, tot, acc, best):
    d = {}
    for p in xy:
      b = d.get(p[0]) or acc()
      b.add(p[1]); d[p[0]] = b
    if len(keys(d)) > 1:
      for k, v in d.items():
        if big(v.n, len(xy)):
          best([val(v, tot - v), c.at, k])

# `Num(name?:str, at?:int) -> Num`
# Summary of a numeric column. A trailing "-" in the name means
# the goal is to minimize it.
class Num(Col):
  def __init__(i, name=None, at=None):
    i.at, i.name, i.n, i.mu, i.m2 = at or 0, name or "", 0, 0, 0
    i.heaven = 0 if i.name.endswith("-") else 1

  # `Num.add(v:num, inc?:int) -> num`
  # One-pass update of mu and m2, forwards (inc=1) or in reverse
  # (inc=-1).
  def add(i, v, inc=1):
    if v == "?": return v
    i.n  = i.n + inc
    d    = v - i.mu
    i.mu = i.mu + inc * d / (i.n or TINY)   # n is 0 once all is forgotten
    i.m2 = i.m2 + inc * d * (v - i.mu); return v

  # `Num.mid() -> num`
  # Center: the mean.
  def mid(i): return i.mu

  # `Num.div() -> num`
  # Diversity: standard deviation.
  def div(i):
    return 0 if i.n < 2 else sqrt(max(i.m2, 0) / (i.n - 1))

  # `Num.norm(v:num) -> num`
  # v's cdf, via a logistic; 0..1.
  def norm(i, v):
    if v == "?": return v
    z = (v - i.mu) / (i.div() + TINY)
    return 1 / (1 + exp(-1.702 * max(-3, min(3, z))))

  # `Num.holds(x:num, v:num) -> bool`
  # Numbers split at a threshold.
  def holds(i, x, v): return x == "?" or x <= v

  # `Num - Num -> Num`
  # tot - v: a new Num holding what is left.
  def __sub__(i, j):
    n = i.n - j.n
    if n < 1: return Num(i.name, i.at)
    d = j.mu - i.mu
    return new(Num, name=i.name, at=i.at, heaven=i.heaven,
               n=n, mu=(i.n*i.mu - j.n*j.mu) / n,
               m2=max(0, i.m2 - j.m2 - d*d*i.n*j.n/n))

  # `Num.reset()` -- back to empty.
  def reset(i): i.n, i.mu, i.m2 = 0, 0, 0

  # `Num.dist(a:num, b:num) -> num`
  # Gap between two numbers; 0..1. An unknown cell is pushed to
  # whichever end is further away.
  def dist(i, a, b):
    if a == "?" and b == "?": return 1
    a, b = i.norm(a), i.norm(b)
    if a == "?": a = 0 if b > 0.5 else 1
    if b == "?": b = 0 if a > 0.5 else 1
    return abs(a - b)

  # `Num.cuts(xy:list, tot:col, acc:fun, best:fun)`
  # Cuts between each distinct, sorted x. One pass: the left
  # summary grows, the right is `tot` minus it.
  def cuts(c, xy, tot, acc, best):
    xy.sort(key=lambda a: a[0])
    here = acc()
    for j, p in enumerate(xy, 1):
      here.add(p[1])
      if j < len(xy) and p[0] != xy[j][0] and big(j, len(xy)):
        best([val(here, tot - here), c.at, p[0]])

### tables -----------------------------------------------------
# A Tbl is rows plus the column summaries those rows built. Row 1
# of any source is the header, and the header alone decides each
# column's kind and role.

# `Cols(names:list) -> Cols`
# Sort the header names into their roles: a trailing "!" is the
# class, "+" or "-" a goal, "X" is ignored, the rest are the x
# (independent) columns.
class Cols(Obj):
  def __init__(i, names):
    all, x, y, klass = [], [], [], None
    for at, s in enumerate(names):
      all.append(Col(s, at))
      if   s.endswith("!"): klass = all[at]
      elif s.endswith(("+", "-")): y.append(all[at])
      elif s[-1:] != "X": x.append(all[at])
    i.names, i.all, i.x, i.y, i.klass = names, all, x, y, klass

  # `Cols.add(row:row, inc?:int) -> row`
  # Fold a row into every column.
  def add(i, row, inc=1):
    for c in i.all: c.add(row[c.at], inc)
    return row

# `Tbl(src:list|iterator) -> Tbl`
# Fold rows into fresh columns; row 1 is the header.
class Tbl(Obj):
  mid = model = None

  def __init__(i, src):
    src = iter(src)
    i.rows, i.cols = [], Cols(next(src))
    adds(src, i)

  # `Tbl.add(row:row) -> row`
  # Keep the row; update the summaries.
  def add(i, row):
    i.rows.append(i.cols.add(row))
    i.mid = None
    return row

  # `Tbl.clone(rows?:list) -> Tbl`
  # Same header, fresh summaries. Clones of a live model stay
  # live, so labels still arrive on demand.
  def clone(i, rows=None):
    u = adds(rows, Tbl([i.cols.names]))
    u.model = i.model
    return u

  # `Tbl.mids() -> row`
  # Centroid of this table: every column's middle, cached.
  def mids(i):
    i.mid = i.mid or [c.mid() for c in i.cols.all]
    return i.mid

  # `Tbl.sub(row:row) -> row`
  # Forget a row. All resets happen here, so an emptied table
  # ends up with genuinely fresh columns, not drifted ones.
  def sub(i, row):
    i.cols.add(row, -1)
    i.mid = None
    for j, r in enumerate(i.rows):
      if r is row: del i.rows[j]; break
    if len(i.rows) == 0:
      for c in i.cols.all: c.reset()
    return row

  ## distance: two rows, one number. Gaps per column are 0..1,
  ## and minkowski folds them into one 0..1 distance: `distx`
  ## over the independent columns, `disty` from the goals to
  ## heaven (0 = best). `disty` is also the seam where an
  ## external model gets asked for a label.

  # `Tbl.distx(row1:row, row2:row) -> num`
  # Gap over the x columns; 0..1.
  def distx(i, row1, row2):
    return minkowski(i.cols.x,
                     lambda c: c.dist(row1[c.at], row2[c.at]))

  # `Tbl.label(row:row) -> row`
  # Ask `i.model` for this row's goals, then fold them in.
  def label(i, row):
    f = i.model([row[c.at] for c in i.cols.x], len(i.cols.y))
    for j, y in enumerate(i.cols.y):
      row[y.at] = y.add(f[j])
    return row

  # `Tbl.disty(row:row) -> num`
  # Gap to heaven; 0 = best. Rows born "?" get labelled on
  # demand, right here.
  def disty(i, row):
    if i.model and row[i.cols.y[0].at] == "?":
      i.label(row)
    return minkowski(i.cols.y,
                     lambda y: abs(y.norm(row[y.at]) - y.heaven))

  # `Tbl.Y() -> fun`
  # disty as a first-class key function, for keysort and map.
  def Y(i): return lambda r: i.disty(r)

  ## clusters: recursive halving on two far-apart poles. One
  ## projection per split, no centroids, no matrix: cheap enough
  ## to run on a pool nobody has labelled yet.

  # `Tbl.poles(rows:list, lo?:row, hi?:row) -> fun, row, row`
  # Find two far poles and return the projector that ranks any
  # row between them, best pole first.
  def poles(i, rows, lo=None, hi=None):
    def far(r):
      t = keysort(rows, lambda z: i.distx(z, r))
      return t[-1]
    lo = lo or far(rows[rand(len(rows)) - 1])
    hi = hi or far(lo)
    if i.disty(lo) > i.disty(hi): lo, hi = hi, lo
    c = i.distx(lo, hi) + TINY
    return (lambda r: (i.distx(lo, r)**2 + c*c
                       - i.distx(hi, r)**2) / (2*c)), lo, hi

  # `Tbl.halve(rows?:list) -> row, row, list, list`
  # Split on the far poles, best half first.
  def halve(i, rows=None):
    rows = rows or i.rows
    fun, a, b = i.poles(some(rows, the.few))
    rows = keysort(rows, fun)
    n = len(rows) // 2
    return a, b, rows[:n], rows[n:]

  ## acquire: label few rows, cull the pool toward the good
  ## pole, loop. lab is a plain list of labelled rows; acquire
  ## rebuilds its private seen set (keyed by row identity) on
  ## each entry. When a pool dries with budget left, acquirer
  ## reshuffles and goes again, anchored at the best and worst
  ## labels seen so far.

  # `Tbl.acquire(rows:list, cap:int, lab:list, lo?:row,
  # hi?:row) -> list`
  # One sweep: spend up to `the.more` labels per round, then
  # keep the `the.keepf` fraction of the pool nearest the good
  # pole. Stops when the budget is gone or the pool is small.
  def acquire(i, rows, cap, lab, lo=None, hi=None):
    seen = {id(r) for r in lab}
    while len(rows) >= 2*the.leaf:
      more, new = min(the.more, cap - len(lab)), []
      for r in rows:               # new = labels in this pool
        if id(r) in seen: new.append(r)
        elif more > 0:
          more = more - 1; seen.add(id(r))
          lab.append(r); new.append(r)
      if len(lab) >= cap: return lab      # budget spent
      rows = keysort(rows, i.poles(new, lo, hi)[0])[
               :max(1, floor(the.keepf * len(rows)))]
    return lab

  # `Tbl.acquirer(cap:int) -> list`
  # Sweep until the budget is spent or no sweep makes progress.
  # Returns the labelled rows, best first.
  def acquirer(i, cap):
    lab, lo, hi = [], None, None
    while True:
      b4  = len(lab)
      lab = i.acquire(shuffle(i.rows), cap, lab, lo, hi)
      if (len(lab) >= cap or len(lab) >= len(i.rows) or
          len(lab) == b4): break          # full, or no progress
      t = keysort(lab, i.Y())
      lo, hi = t[0], t[-1]                # best+worst seen
    return keysort(lab, i.Y())

  ## discretize: find good cuts, places where splitting the x
  ## values most purifies some y summary. All candidates feed
  ## one `least` reducer; no cut lists are ever built.

  # `Tbl.cuts(rows:list, c:col, Y:fun, acc:fun, best:fun)`
  # Column c feeds its splits to `best`, skipping "?" cells.
  def cuts(i, rows, c, Y, acc, best):
    xy = [[r[c.at], Y(r)] for r in rows if r[c.at] != "?"]
    tot = adds([p[1] for p in xy], acc())
    c.cuts(xy, tot, acc, best)

  # `Tbl.bestcut(rows:list, Y:fun, acc:fun, best:fun) -> list?`
  # Champion cut over all x columns, as [val, at, v].
  def bestcut(i, rows, Y, acc, best):
    for c in i.cols.x: i.cuts(rows, c, Y, acc, best)
    return best()

  # `Tbl.divide(rows:list, c:col, v:any) -> list, list`
  # Rows that hold c<=v (or c==v), and rows that do not.
  def divide(i, rows, c, v):
    yes, no = [], []
    for r in rows:
      (yes if c.holds(r[c.at], v) else no).append(r)
    return yes, no

  ## score: how good was that answer, honestly? `wins` grades a
  ## row against an oracle pass over the whole pool, and
  ## `holdout` makes the method earn its grade on rows it never
  ## saw.

  # `Tbl.wins(rows?:list) -> fun`
  # Grader: row -> percent of the gap to the pool best that was
  # closed. Closed to [-100,100]; 100 = the pool best, 0 = no
  # better than the median row.
  def wins(i, rows=None):
    ys = sorted(i.disty(r) for r in rows or i.rows)
    lo, b4 = ys[0], ys[len(ys) // 2]
    return lambda r: max(-100, min(100,
      100*(1 - (i.disty(r) - lo) / (b4 - lo + TINY))))

  # `Tbl.holdout(how?:fun) -> row`
  # Label the train half via `how`, grow a tree, use it to rank
  # the unseen test half, then label the best `the.check` of
  # that ranking and return the winner.
  def holdout(i, how=None):
    how   = how or (lambda t2, cap: t2.acquirer(cap))
    rows  = shuffle(i.rows)
    n     = len(rows) // 2
    train = rows[:n]
    test  = rows[n:]
    lab   = how(i.clone(train), the.budget - the.check)
    assert len(lab) + the.check <= the.budget   # spend, counted
    t     = Tree(i, lab)
    top   = keysort(test, lambda r: t.leaf(i, r))[:the.check]
    return keysort(top, i.Y())[0]

# `adds(src?:list|iterator, i?:col|Tbl) -> col|Tbl`
# Fold a list or an iterator into a summary; a Num by default.
def adds(src=None, i=None):
  i = i or Num()
  for v in src or []: i.add(v)
  return i

# `minkowski(cols:list, f:fun) -> num`
# p-norm mean of f(col), with p from `the.p`.
def minkowski(cols, f):
  d, n = 0, TINY
  for c in cols: n, d = n + 1, d + f(c) ** the.p
  return (d / n) ** (1 / the.p)

# `Node(tbl:Tbl, rows?:list) -> Node`
# Tree of halves, halving until a node is too small to bother
# splitting.
class Node(Obj):
  a = b = lo = hi = None

  def __init__(i, tbl, rows=None):
    rows   = rows or tbl.rows
    i.here = tbl.clone(rows)
    if len(rows) >= 2 * the.stop:
      a, b, lo, hi = tbl.halve(rows)
      i.a, i.b = a, b
      if len(lo) > 0 and len(hi) > 0:
        i.lo = Node(tbl, lo)
        i.hi = Node(tbl, hi)

  # `Node.leaf(row:row) -> Node`
  # Walk a row down to its leaf, going to whichever pole is
  # nearer at each level.
  def leaf(i, row):
    while i.lo:
      t = i.here
      i = i.lo if t.distx(row, i.a) <= t.distx(row, i.b) else i.hi
    return i

# `val(a:col, b:col) -> num`
# Mean diversity of two summaries, weighted by their sizes.
def val(a, b):
  return (a.div()*a.n + b.div()*b.n) / (a.n + b.n + TINY)

# `big(lo:int, n:int) -> bool`
# True when both sides of a cut hold at least `the.leaf`.
def big(lo, n):
  return the.leaf <= lo and lo <= n - the.leaf

### trees ------------------------------------------------------
# Recursive best-cut trees over the discretizer above, plus
# walk/sides: visit every pruning of a grown tree.

# `Tree(tbl:Tbl, rows:list, Y?:fun, acc?:class, lvl?:int) -> Tree`
# Grow to `the.maxd`, splitting on the best cut each time. Each
# node carries its rows, its loss, and the best loss anywhere
# below it. `lvl` is this node's depth; callers leave it out.
class Tree(Obj):
  at = v = yes = no = mu = loss = None

  def __init__(t, tbl, rows, Y=None, acc=None, lvl=0):
    Y   = Y or tbl.Y()
    acc = acc or Num
    ys  = adds([Y(r) for r in rows], acc())
    t.mu, t.leafs = ys.mid(), 1
    t.here = tbl.clone(rows)
    t.loss = ys.div() if isinstance(ys, Sym) else ys.mid()
    t.val  = t.loss
    if len(rows) >= 2*the.leaf and lvl < the.maxd:
      b = tbl.bestcut(rows, Y, acc, least())
      if b:
        c = tbl.cols.all[b[1]]
        yes, no = tbl.divide(rows, c, b[2])
        if len(yes) > 0 and len(no) > 0:
          t.at, t.v = b[1], b[2]
          t.yes   = Tree(tbl, yes, Y, acc, lvl+1)
          t.no    = Tree(tbl, no,  Y, acc, lvl+1)
          t.val   = min(t.yes.val, t.no.val)
          t.leafs = t.yes.leafs + t.no.leafs

  # `Tree.leafed() -> Tree`
  # x, collapsed to one leaf.
  def leafed(x):
    return new(Tree, mu=x.mu, loss=x.loss,
               val=x.loss, leafs=1, here=x.here)

  # `Tree.walk(fun:fun)`
  # Call fun on every pruning of tree t.
  def walk(t, fun):
    if t.at is None: return fun(t)
    t.yes.sides(lambda yes:
      t.no.sides(lambda no:
        fun(new(Tree, at=t.at, v=t.v, here=t.here,
                yes=yes, no=no,
                val=min(yes.val, no.val),
                leafs=yes.leafs + no.leafs))))

  # `Tree.sides(fun:fun)`
  # t as one leaf, then all of t's prunings.
  def sides(t, fun):
    fun(t.leafed())
    if t.at is not None: t.walk(fun)

  # `Tree.leaf(tbl:Tbl, row:row) -> num`
  # Walk a row to its leaf; the leaf's mean is the guess.
  def leaf(t, tbl, row):
    while t.at is not None:
      c = tbl.cols.all[t.at]
      t = t.yes if c.holds(row[t.at], t.v) else t.no
    return t.mu

  ## tree show: one row per node: n, d2h, then each goal's mean
  ## under its own header column; tree structure trails on the
  ## right.

  # `Tree.leaves(fun:fun)`
  # Call fun on every leaf below t.
  def leaves(t, fun):
    if t.at is not None:
      t.yes.leaves(fun)
      t.no.leaves(fun)
    else: fun(t)

  # `Tree.gstr() -> str`
  # This node's goal means, as aligned columns.
  def gstr(t):
    return "".join("%9s" % show(g.mid()) for g in t.here.cols.y)

  # `Tree.show(tbl:Tbl)`
  # Print the whole tree. The best and worst leaves are marked
  # UP and DOWN. Siblings print lower `mu` first, so the best
  # branch is always the one above.
  def show(t, tbl):
    lo, hi = huge, -huge                # leaf extremes,
    def note(l):                        # then a header
      nonlocal lo, hi
      lo, hi = min(lo, l.mu), max(hi, l.mu)
    def recurse(t, pre, txt):
      m = (UP   if t.at is None and t.mu == lo else   # best leaf
           DOWN if t.at is None and t.mu == hi else " ")  # worst
      print("%s%4d %5.2f%s  %s" % (
        m, len(t.here.rows), t.mu, t.gstr(), pre + txt))
      if t.at is not None:              # structure right
        c   = tbl.cols.all[t.at]
        say = lambda op: c.name + op + show(t.v)
        pre = pre + ("" if txt == "" else "|  ")
        a = [t.yes, " == " if isinstance(c, Sym) else " <= "]
        b = [t.no,  " ~= " if isinstance(c, Sym) else " >  "]
        if b[0].mu < a[0].mu: a, b = b, a     # best first
        recurse(a[0], pre, say(a[1]))
        recurse(b[0], pre, say(b[1]))
    t.leaves(note)
    print(" %4s %5s" % ("n", "d2h") +
          "".join("%9s" % g.name for g in t.here.cols.y))
    recurse(t, "", "")

### statistics -------------------------------------------------
# Is that gap real, or is it noise? Three cheap tests, each
# asking a different question, and `same` only says yes when all
# three agree. `ranks` then turns a bag of treatments into ranks,
# where ties share a number.

# `cohen(xs:list, ys:list) -> num`
# Mean gap, in pooled-sd units.
def cohen(xs, ys):
  x, y = adds(xs), adds(ys)
  n, m = x.n, y.n
  sd = sqrt(((n-1)*x.div()**2 + (m-1)*y.div()**2) / (n+m-2))
  return abs(x.mu - y.mu) / (sd + TINY)

# `ks(xs:list, ys:list) -> num`
# Max cdf gap, in critical units. Walks both cdfs, one distinct
# value at a time. Sorted lists in.
def ks(xs, ys):
  nx, ny  = len(xs), len(ys)
  d, p, q = 0, 0, 0
  while p < nx and q < ny:
    v = min(xs[p], ys[q])
    while p < nx and xs[p] == v: p = p + 1
    while q < ny and ys[q] == v: q = q + 1
    d = max(d, abs(p / nx - q / ny))
  return d / ((nx + ny) / (nx * ny)) ** 0.5

# `cliffs(xs:list, ys:list) -> num`
# Rank imbalance; 0..1. As x ascends, j and k (the count of ys
# below and at-or-below x) only ever advance. Sorted lists in.
def cliffs(xs, ys):
  gt, lt, j, k = 0, 0, 0, 0
  for x in xs:
    while j < len(ys) and ys[j] <  x: j = j + 1; k = j
    while k < len(ys) and ys[k] == x: k = k + 1
    gt = gt + j; lt = lt + len(ys) - k
  return abs(gt - lt) / (len(xs) * len(ys))

# `same(xsort:list, ysort:list, Cohen?:num, Ks?:num,
# Cliffs?:num) -> bool`
# All three tests must agree before two samples count as the
# same. `and` is lazy, so the cheap test runs first. Sorted lists
# in.
def same(xsort, ysort, Cohen=None, Ks=None, Cliffs=None):
  return (cohen( xsort, ysort) <= (Cohen  or .35)
      and cliffs(xsort, ysort) <= (Cliffs or .195)
      and ks(    xsort, ysort) <= (Ks     or 1.36))

# `ranks(d:dict, big?:bool) -> {winners:list, ranks:dict}`
# Rank the treatments in d (name -> list of results) by their
# medians, best first. A treatment that is `same` as the one
# above it shares its rank. Returns the rank-0 winners and the
# whole rank table.
def ranks(d, big=None):
  mid  = lambda t: t[len(t) // 2]
  dd   = {k: sorted(v) for k, v in d.items()}
  sign = -1 if big else 1
  out, win, rank, best = {}, [], -1, None
  for k in keysort(keys(dd), lambda k: sign * mid(dd[k])):
    if best is None or not same(dd[best], dd[k]):
      rank, best = rank + 1, k
    if rank == 0: win.append(k)
    out[k] = rank
  return {"winners": win, "ranks": out}

### the Lua's class names --------------------------------------
# Other names for the classes above, so code written against the
# Lua's spelling still runs.
NUM, SYM, COLS, TBL, NODE, TREE, THE = Num, Sym, Cols, Tbl, Node, Tree, The

### the end ----------------------------------------------------
srand(the.seed)   # default stream; callers may reseed later
