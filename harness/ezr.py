"""ezr.py: the ezr library as ported in homework eg0..eg6, merged into one
file by harness/build_ezr.py. Do not edit by hand; rebuild instead.

Week by week: rand (eg0); columns Num, Sym (eg1); tables and distances
(eg2); clustering, Tbl3 (eg3); trees, Tbl4 (eg4); active learning, Tbl5
(eg5); statistics and ranking, Tbl (eg6). Settings live in `the`.
"""
import csv as _csv, json as _json, math, os, re, sys
from math import exp, floor, inf, log, sqrt
from types import SimpleNamespace as o

the = o(
  file='data/auto93.csv',   # data file
  seed=1234567891,   # random seed
  round=2,   # decimals shown
  p=2,   # minkowski coefficient
  few=128,   # sample size for cheap guesses
  stop=32,   # min rows before a split halts
  leaf=3,   # tree: min rows in one leaf
  maxd=4,   # tree: max depth
  budget=12,   # acquire: max labels (the homework's 50, replaced by the experiment's label budget)
  check=5,   # holdout: test rows labelled
  keepf=0.66,   # acquire: pool kept per cull
  more=4,   # acquire: labels per round
)

def _override():
  """Change settings at run time without editing any script: JSON in the
  EZR_SETTINGS environment variable, else in ezr_settings.json beside
  this file. Only names already in `the` are taken."""
  src = os.environ.get("EZR_SETTINGS")
  if src is None:
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ezr_settings.json")
    src = open(f).read() if os.path.exists(f) else "{}"
  for k, v in _json.loads(src).items():
    if hasattr(the, k): setattr(the, k, v)

_override()

#====================================================================== eg0
Seed = 1234567891

def srand(n=None):
  "Reseed with any integer; lands in 1..2^31-2."
  global Seed
  Seed = math.floor(1234567891 if n is None else n) % 2147483647
  if Seed <= 0:
    Seed = Seed + 2147483646

def rand(lo=None, hi=None):
  """No args: a float in [0,1). One arg n: an int in 1..n.
  Two args: an int in lo..hi."""
  global Seed
  Seed = (16807 * Seed) % 2147483647
  x = Seed / 2147483647
  if lo is None:
    return x
  if hi is None:
    lo, hi = 1, lo
  return lo + math.floor(x * (hi - lo + 1))

#====================================================================== eg1
TINY = 1e-32

def say(x):
  "Lua's show: lists print keyless, dicts as sorted `:k v` pairs."
  if isinstance(x, float):
    if x == floor(x): return f"{x:.0f}"
    n = 10 ** the.round               # lua's round: a whole result loses
    v = floor(x * n + 0.5) / n        # its decimal point, and trailing
    return f"{v:.0f}" if v == floor(v) else str(v)   # zeros never appear
  if isinstance(x, (list, tuple)):
    return "{" + " ".join(say(v) for v in x) + "}"
  if isinstance(x, dict): return "{" + " ".join(sorted(
    f":{k} {say(v)}" for k,v in x.items()if str(k)[0]!="_"))+"}"
  return str(x)

def thing(s):
  if (s[1:] if s[:1]=="-" else s).isdigit(): return int(s)
  try: return float(s)
  except ValueError: return s=="True" or (s!="False" and s)

#------------------------------------------------------ the protocol
class Num:
  "A numeric column: n, mu and m2, updated by Welford's method."

  # lua: function Num(name,at)
  #        name = name or ""
  #        return new(NUM, {at=at or 1, name=name, n=0, mu=0, m2=0,
  #                         heaven = name:find"-$" and 0 or 1}) end
  def __init__(i, name="", at=0):
    i.at, i.name = at, name
    i.n, i.mu, i.m2 = 0, 0, 0
    i.heaven = 0 if name.endswith("-") else 1

  def __repr__(i): return say(vars(i))

  # lua: function NUM.add(i,v,inc,    d)
  #        if v == "?" then return v end
  #        inc  = inc or 1
  #        i.n  = i.n + inc
  #        d    = v - i.mu
  #        i.mu = i.mu + inc * d / i.n
  #        i.m2 = i.m2 + inc * d * (v - i.mu); return v end
  def add(i, v, inc=1):
    "Welford, forwards (inc=1) or in reverse (inc=-1)."
    if v == "?": return v
    i.n += inc
    d = v - i.mu
    i.mu += inc * d / i.n
    i.m2 += inc * d * (v - i.mu)
    return v

  # lua: NUM.mid returns i.mu
  def mid(i):
    "Centre: the mean."
    return i.mu

  # lua: function NUM.div(i)
  #        return i.n < 2 and 0 or sqrt(max(i.m2,0) / (i.n-1)) end
  def div(i):
    "Diversity: the standard deviation."
    return 0 if i.n < 2 else sqrt(max(i.m2, 0) / (i.n - 1))

  # lua: function NUM.reset(i) i.n, i.mu, i.m2 = 0, 0, 0 end
  def reset(i):
    "Back to empty."
    i.n, i.mu, i.m2 = 0, 0, 0

  # lua: function NUM.norm(i,v,    z)
  #        if v == "?" then return v end
  #        z = (v - i.mu) / (i:div() + TINY)
  #        return 1 / (1 + exp(-1.702 * max(-3, min(3, z)))) end
  def norm(i, v):
    "v's cdf, via a logistic; 0..1."
    if v == "?": return v
    z = (v - i.mu) / (i.div() + TINY)
    return 1 / (1 + exp(-1.702 * max(-3, min(3, z))))

  # lua: function NUM.dist(i,a,b)
  #        if a == "?" and b == "?" then return 1 end
  #        a, b = i:norm(a), i:norm(b)
  #        if a == "?" then a = b > 0.5 and 0 or 1 end
  #        if b == "?" then b = a > 0.5 and 0 or 1 end
  #        return abs(a - b) end
  def dist(i, a, b):
    "Gap between two numbers; 0..1."
    if a == "?" and b == "?": return 1
    a, b = i.norm(a), i.norm(b)
    if a == "?": a = 0 if b > 0.5 else 1
    if b == "?": b = 0 if a > 0.5 else 1
    return abs(a - b)

  # lua: function NUM.holds(i,x,v) return x == "?" or x <= v end
  def holds(i, x, v):
    "Does cell x fall on the yes side of a cut at v?"
    return x == "?" or x <= v

  # lua: function NUM.__sub(i,j,    n,d)
  #        n = i.n - j.n
  #        if n < 1 then return Num(i.name, i.at) end
  #        d = j.mu - i.mu
  #        return new(NUM, {name=i.name, at=i.at,
  #                  heaven=i.heaven, n=n,
  #                  mu=(i.n*i.mu - j.n*j.mu) / n,
  #                  m2=max(0, i.m2 - j.m2 - d*d*i.n*j.n/n)}) end
  def __sub__(i, j):
    "Whole column minus whole column: what is left of i after j."
    n = i.n - j.n
    if n < 1: return Num(i.name, i.at)
    d = j.mu - i.mu
    out = Num(i.name, i.at)
    out.n = n
    out.mu = (i.n*i.mu - j.n*j.mu) / n
    out.m2 = max(0, i.m2 - j.m2 - d*d*i.n*j.n/n)
    return out

class Sym:
  "A symbolic column: nothing but the counts."

  # lua: function Sym(name,at)
  #        return new(SYM, {at=at or 1, name=name or "",
  #                         n=0, has={}}) end
  def __init__(i, name="", at=0):
    i.at, i.name = at, name
    i.n, i.has = 0, {}

  def __repr__(i): return say(vars(i))

  # lua: function SYM.add(i,v,inc)
  #        if v == "?" then return v end
  #        inc = inc or 1
  #        i.n = i.n + inc
  #        i.has[v] = inc + (i.has[v] or 0)
  #        if i.has[v] <= 0 then i.has[v] = nil end
  #        return v end
  def add(i, v, inc=1):
    "Count a symbol; inc=-1 forgets it."
    if v == "?": return v
    i.n += inc
    i.has[v] = inc + i.has.get(v, 0)
    if i.has[v] <= 0: del i.has[v]
    return v

  # lua: function SYM.mid(i,    hi,out)
  #        hi = -1
  #        for k, n in pairs(i.has) do
  #          if n > hi then hi, out = n, k end end
  #        return out end
  def mid(i):
    "Centre: the mode, the most common symbol."
    hi = -1
    out = None
    for k, n in i.has.items():
      if n > hi: hi, out = n, k
    return out

  # lua: function SYM.div(i)
  #        return sum(i.has, function(n,    p)
  #          p = n / i.n
  #          return -p * log(p) / log(2) end) end
  def div(i):
    "Diversity: entropy of the counts, in bits."
    return sum(-p * log(p) / log(2)
               for p in (n / i.n for n in i.has.values()))

  # lua: function SYM.reset(i) i.n, i.has = 0, {} end
  def reset(i):
    "Back to empty."
    i.n, i.has = 0, {}

  # lua: function SYM.norm(i,v) return v end
  def norm(i, v):
    "Syms have no cdf, so v comes back untouched."
    return v

  # lua: function SYM.dist(i,a,b)
  #        if a == "?" and b == "?" then return 1 end
  #        return a ~= b and 1 or 0 end
  def dist(i, a, b):
    "Gap between two symbols; 0 if equal, else 1."
    if a == "?" and b == "?": return 1
    return 1 if a != b else 0

  # lua: function SYM.holds(i,x,v) return x == "?" or x == v end
  def holds(i, x, v):
    "Does cell x fall on the yes side of a cut at v?"
    return x == "?" or x == v

  # lua: function SYM.__sub(i,j,    out,n)
  #        out = Sym(i.name, i.at)
  #        for k,v in pairs(i.has) do
  #          n = v - (j.has[k] or 0)
  #          if n > 0 then out.has[k] = n; out.n = out.n + n end end
  #        return out end
  def __sub__(i, j):
    "Whole column minus whole column: what is left of i after j."
    out = Sym(i.name, i.at)
    for k, v in i.has.items():
      n = v - j.has.get(k, 0)
      if n > 0:
        out.has[k] = n
        out.n += n
    return out

#--------------------------------------------------- check your port
# 1. Welford converges. Adding 10,20,30 one at a time gives mu
#    10,15,20 and sd 0,7.07,10. The first value fixes mu with no
#    spread yet, so div() returns 0 while n < 2. Each later value
#    drags mu by d/n, a step that shrinks as n grows, and grows m2 by
#    the product of the errors measured before and after that move.
# 2. Entropy of a,a,a is 0 bits: one symbol, p=1, and -1*log2(1) is 0,
#    so no surprise is left to measure. Entropy of a,b,c is log2(3) =
#    1.58 bits: three equally likely symbols, the most diverse a 3-way
#    column can be.
# 3. The assert needs < 1e-9 because Welford's reverse pass is not the
#    algebraic inverse of the forward pass. Floats are binary
#    fractions of fixed width, so every add rounds, and adding then
#    subtracting the same 50 values retraces a slightly different path
#    -- measured here at 3.3e-16, a few units in the last place. "=="
#    asks whether the exact bits match; what we mean is "equal to
#    within rounding", which is a tolerance. Never compare computed
#    floats with ==.
# 4. Done in eg0: ../eg0/rand.lua and ../eg0/rand.py print the same 20
#    numbers, and `rand` is imported from there above rather than
#    copied, so the two can never drift apart.
def adds(src, i=None):
  "Fold a list or an iterator into a summary; a Num by default."
  i = Num() if i is None else i
  for v in src: i.add(v)
  return i

#====================================================================== eg2
def cells(file):
  "Stream a csv, coercing each cell. Bare paths sit here."
  with open(file) as f:
    for row in _csv.reader(f):
      yield [thing(s) for s in row]

#------------------------------------------------------ tables
def Col(name, at=0):
  "Kind from the first letter: lowercase makes a Sym."
  # lua: return (name:find"^%l" and Sym or Num)(name,at)
  return (Sym if name[:1].islower() else Num)(name, at)

class Cols:
  "Header names sorted into roles: x, y, klass, ignore."

  # lua: function Cols(names,    all,x,y,klass)
  #        all, x, y = {}, {}, {}
  #        for at, s in ipairs(names) do
  #          all[at] = Col(s, at)
  #          if s:find"!$" then klass = all[at]
  #          elseif s:find"[+-]$" then y[#y+1] = all[at]
  #          elseif s:sub(-1) ~= "X" then x[#x+1] = all[at]
  #          end end
  #        return new(COLS, {names=names,all=all,x=x,y=y,
  #                          klass=klass}) end
  def __init__(i, names):
    i.names, i.klass = names, None
    i.all, i.x, i.y = [], [], []
    for at, s in enumerate(names):
      i.all.append(Col(s, at))
      if s.endswith("!"): i.klass = i.all[-1]
      elif s[-1] in "+-": i.y.append(i.all[-1])
      elif s[-1] != "X": i.x.append(i.all[-1])

  # lua: function COLS.add(i,row,inc)
  #        for _, c in ipairs(i.all) do
  #          c:add(row[c.at], inc) end
  #        return row end
  def add(i, row, inc=1):
    "Fold a row into every column."
    for c in i.all: c.add(row[c.at], inc)
    return row

class Tbl2:
  "Rows plus the column summaries those rows built."

  # lua: function Tbl2(src)
  #        src = iter(src)
  #        return adds(src, new(TBL, {rows={}, mid=nil,
  #                                   cols=Cols(src())})) end
  def __init__(i, src):
    src = iter(src)
    i.rows, i.mid, i.model = [], None, None
    i.cols = Cols(next(src))
    for row in src: i.add(row)

  # lua: function TBL.add(i,row)
  #        i.rows[#i.rows+1] = i.cols:add(row)
  #        i.mid = nil; return row end
  def add(i, row):
    "Keep the row; update the summaries."
    i.rows.append(i.cols.add(row))
    i.mid = None
    return row

  # lua: function TBL.distx(i,row1,row2)
  #        return minkowski(i.cols.x, function(c)
  #          return c:dist(row1[c.at], row2[c.at]) end) end
  def distx(i, row1, row2):
    "Gap over the x columns; 0..1."
    return minkowski(i.cols.x,
      lambda c: c.dist(row1[c.at], row2[c.at]))

  # lua: function TBL.disty(i,row)
  #        if i.model and row[i.cols.y[1].at] == "?" then
  #          i:label(row) end
  #        return minkowski(i.cols.y, function(y)
  #          return abs(y:norm(row[y.at]) - y.heaven) end) end
  def disty(i, row):
    "Gap to heaven; 0 = best."
    if i.model and row[i.cols.y[0].at] == "?":
      i.label(row)
    return minkowski(i.cols.y,
      lambda y: abs(y.norm(row[y.at]) - y.heaven))

  # lua: function TBL.Y(i)
  #        return function(r) return i:disty(r) end end
  def Y(i):
    "disty as a first-class key function."
    return lambda r: i.disty(r)

# lua: function minkowski(cols,f,    d,n)
#        d, n = 0, TINY
#        for _, c in ipairs(cols) do
#          n, d = n+1, d + f(c) ^ the.p end
#        return (d / n) ^ (1 / the.p) end
def minkowski(cols, f):
  "p-norm mean of f(col), with p from the.p."
  d, n = 0, TINY
  for c in cols:
    n += 1
    d += f(c) ** the.p
  return (d / n) ** (1 / the.p)

#====================================================================== eg3
#------------------------------------------------------ sampling
# lua: function shuffle(lst,    t,j)
#        t = copy(lst)
#        for at = #t, 2, -1 do
#          j = rand(at); t[at],t[j] = t[j],t[at] end
#        return t end
def shuffle(lst):
  """Fisher-Yates; copies first, so the input survives.

  Hand-ported, not random.shuffle, because the point is to burn
  the same rand() calls in the same order as the Lua. Swap that
  out and every number below drifts.
  """
  t = list(lst)
  for at in range(len(t), 1, -1):
    j = rand(at)                      # lua rand(at) is 1..at
    t[at - 1], t[j - 1] = t[j - 1], t[at - 1]
  return t

# lua: function some(lst,k,    t)
#        t = shuffle(lst)
#        for at = #t, min(k,#t)+1, -1 do t[at] = nil end
#        return t end
def some(lst, k):
  "k items at random -- or all of them, if k is too big."
  return shuffle(lst)[:min(k, len(lst))]

#------------------------------------------------------ clusters
class Tbl3(Tbl2):
  """Last week's table, plus this week's two poles.

  Subclassed rather than copied: `distx`, `disty`, `add` and the
  `Cols` machinery all arrive from eg2 and cannot drift.
  """

  # lua: function TBL.clone(i,rows,    u)
  #        u = adds(rows, Tbl3{i.cols.names})
  #        u.model = i.model
  #        return u end
  def clone(i, rows=None):
    "Same header, fresh summaries."
    u = Tbl3([i.cols.names])
    u.model = i.model
    for row in (rows or []): u.add(row)
    return u

  # lua: function TBL.poles(i,rows,lo,hi,    far,c)
  #        far = function(r,    t)
  #                t = keysort(rows, function(z)
  #                      return i:distx(z, r) end)
  #                return t[#t] end
  #        lo = lo or far(rows[rand(#rows)])
  #        hi = hi or far(lo)
  #        if i:disty(lo) > i:disty(hi) then lo, hi = hi, lo end
  #        c = i:distx(lo, hi) + TINY
  #        return function(r) return (i:distx(lo,r)^2 + c*c
  #                 - i:distx(hi,r)^2) / (2*c) end, lo, hi end
  def poles(i, rows, lo=None, hi=None):
    """Two far poles, and the projector that ranks rows between
    them. Best pole first.

    fastmap: one row at random, its farthest neighbour is one
    pole, that pole's farthest neighbour is the other. Two
    sweeps and we hold roughly the longest line through the data.
    """
    def far(r):
      # keysort -> sorted: both are stable and both call the key
      # once per row, so the tie order matches.
      return sorted(rows, key=lambda z: i.distx(z, r))[-1]
    if lo is None: lo = far(rows[rand(len(rows)) - 1])
    if hi is None: hi = far(lo)
    # the only two disty calls in the whole split: see answer 2
    if i.disty(lo) > i.disty(hi): lo, hi = hi, lo
    c = i.distx(lo, hi) + TINY
    def project(r):
      # cosine rule: the leg of r along the lo->hi line
      return (i.distx(lo, r) ** 2 + c * c
              - i.distx(hi, r) ** 2) / (2 * c)
    return project, lo, hi

  # lua: function TBL.halve(i,rows,    fun,a,b,n)
  #        rows = rows or i.rows
  #        fun, a, b = i:poles(some(rows, the.few))
  #        rows = keysort(rows, fun)
  #        n = floor(#rows / 2)
  #        return a, b, slice(rows,1,n), slice(rows,n+1) end
  def halve(i, rows=None):
    "Split on the far poles, best half first."
    if rows is None: rows = i.rows
    # sample first, then poles: Lua evaluates the argument before
    # the call, and both draw on rand(), so the order is load-
    # bearing for reproducing its numbers.
    sample = some(rows, the.few)
    fun, a, b = i.poles(sample)
    rows = sorted(rows, key=fun)
    n = len(rows) // 2
    return a, b, rows[:n], rows[n:]

class Node:
  """A binary chop through data space: log-many splits deep, no
  centroids, no k, and only two labels per split."""

  # lua: function Node(tbl,rows,    recurse)
  #        function recurse(rows,    node,a,b,lo,hi)
  #          node = new(NODE, {here=tbl:clone(rows), a=nil,
  #                            b=nil, lo=nil, hi=nil})
  #          if #rows >= 2 * the.stop then
  #            a, b, lo, hi = tbl:halve(rows)
  #            node.a, node.b = a, b
  #            if #lo > 0 and #hi > 0 then
  #              node.lo, node.hi = recurse(lo), recurse(hi) end end
  #          return node end
  #        return recurse(rows or tbl.rows) end
  def __init__(i, tbl, rows=None):
    i.here = tbl.clone(rows if rows is not None else tbl.rows)
    i.a = i.b = i.lo = i.hi = None
    rows = rows if rows is not None else tbl.rows
    if len(rows) >= 2 * the.stop:
      a, b, lo, hi = tbl.halve(rows)
      i.a, i.b = a, b
      if lo and hi:
        # lo before hi: Lua's multiple assignment evaluates left
        # to right, and each subtree draws on rand().
        i.lo = Node(tbl, lo)
        i.hi = Node(tbl, hi)

  # lua: function NODE.leaf(i,row,    t)
  #        while i.lo do
  #          t = i.here
  #          i = t:distx(row, i.a) <= t:distx(row, i.b)
  #              and i.lo or i.hi end
  #        return i end
  def leaf(i, row):
    """Walk a row down to its leaf, taking the nearer pole.

    "Nearer pole" is algebraically the MIDPOINT cut x <= c/2,
    while halve() cut at the MEDIAN projection, so this does not
    invert halve(): 119 of 398 rows arrive somewhere else.
    Ported faithfully; see test_walk and the README.
    """
    while i.lo:
      t = i.here
      i = i.lo if t.distx(row, i.a) <= t.distx(row, i.b) else i.hi
    return i

  def walk(i):
    "Every leaf below here, left to right."
    if i.lo:
      yield from i.lo.walk()
      yield from i.hi.walk()
    else:
      yield i

#====================================================================== eg4
UP, DOWN = "\u25b2", "\u25bc"          # lua spells these byte by byte

#--------------------------------------------------- discretize
# Good cuts: where splitting x most purifies some y summary.
# Every candidate feeds one `least` reducer, so no list of
# candidate cuts is ever built.
# lua: function least(    lo)
#        return function(x)
#          if x and (lo == nil or x[1] < lo[1]) then lo = x end
#          return lo end end
def least():
  """Min-so-far reducer: offer with f([val,..]), read with f().

  A visitor. The walker never learns what is collected, the
  collector never learns the walking order. O(1) memory over any
  number of candidates, and ties keep the FIRST one offered.
  """
  lo = None
  def f(x=None):
    nonlocal lo
    if x and (lo is None or x[0] < lo[0]): lo = x
    return lo
  return f

# lua: function val(a,b)
#        return (a:div()*a.n + b:div()*b.n)
#               / (a.n + b.n + TINY) end
def val(a, b):
  """Score a cut: the expected diversity of its two sides.

  Size-weighted, because a random row lands in a with
  probability a.n/n. Lower is better: both sides have made up
  their minds. Never asks whether y is a Num or a Sym, so the
  same tree does regression, classification or disty.
  """
  return (a.div()*a.n + b.div()*b.n) / (a.n + b.n + TINY)

# lua: function big(lo,n)
#        return the.leaf <= lo and lo <= n - the.leaf end
def big(lo, n):
  "True when both sides of a cut keep at least the.leaf rows."
  return the.leaf <= lo <= n - the.leaf

# lua: function SYM.cuts(c,xy,tot,acc,best,    d,b)
#        d = {}
#        for _,p in ipairs(xy) do
#          b = d[p[1]] or acc()
#          b:add(p[2]); d[p[1]] = b end
#        if #keys(d) > 1 then
#          for k,v in pairs(d) do
#            if big(v.n, #xy) then
#              best{val(v, tot - v), c.at, k} end end end end
def sym_cuts(c, xy, tot, acc, best):
  "One cut per symbol: x == k against everything else."
  d = {}
  for x, y in xy:
    d.setdefault(x, acc()).add(y)
  if len(d) > 1:
    for k, v in d.items():
      if big(v.n, len(xy)):
        best([val(v, tot - v), c.at, k])

# lua: function NUM.cuts(c,xy,tot,acc,best,    here)
#        table.sort(xy, function(a,b) return a[1] < b[1] end)
#        here = acc()
#        for j,p in ipairs(xy) do
#          here:add(p[2])
#          if j < #xy and p[1] ~= xy[j+1][1] and big(j,#xy) then
#            best{val(here, tot - here),c.at,p[1]} end end end
def num_cuts(c, xy, tot, acc, best):
  """Every cut of a sorted column, scored in ONE pass.

  The left summary grows a row at a time; the right side is
  never built, it is `tot - here` by week 1's subtraction
  algebra. O(n), not the obvious O(n*n) -- and it works only
  because `here` is a PREFIX of the sort. See answer 1.
  """
  xy.sort(key=lambda p: p[0])
  here = acc()
  for j, p in enumerate(xy, 1):       # lua is 1-based; j is a count
    here.add(p[1])
    if j < len(xy) and p[0] != xy[j][0] and big(j, len(xy)):
      best([val(here, tot - here), c.at, p[0]])

# the Lua writes `function NUM.cuts(..)` straight into the NUM
# table it built earlier, so the column protocol gains a verb
# after the fact. Same move here: attach, do not subclass, since
# Cols builds Num/Sym directly and nothing below should
# have to ask which kind of column it holds.
Num.cuts, Sym.cuts = num_cuts, sym_cuts

#-------------------------------------------------------- table
class Tbl4(Tbl3):
  """Week 3's table, plus the three verbs a tree needs.

  `clone` arrives from eg3, and `distx`/`disty`/`Y`/`Cols` from
  eg2, so none of it can drift.
  """

  # lua: function TBL.cuts(i,rows,c,Y,acc,best,    xy,tot)
  #        xy = {}
  #        for _,r in ipairs(rows) do
  #          if r[c.at] ~= "?" then
  #            push(xy, {r[c.at], Y(r)}) end end
  #        tot = adds(map(xy, 2), acc())
  #        c:cuts(xy, tot, acc, best) end
  def cuts(i, rows, c, Y, acc, best):
    "Feed one column's splits to `best`, skipping '?' cells."
    xy = [[r[c.at], Y(r)] for r in rows if r[c.at] != "?"]
    tot = adds([p[1] for p in xy], acc())
    c.cuts(xy, tot, acc, best)

  # lua: function TBL.bestcut(i,rows,Y,acc,best)
  #        for _,c in ipairs(i.cols.x) do
  #          i:cuts(rows,c,Y,acc,best) end
  #        return best() end
  def bestcut(i, rows, Y, acc, best):
    "Champion cut over every x column, as [val, at, v]."
    for c in i.cols.x: i.cuts(rows, c, Y, acc, best)
    return best()

  # lua: function TBL.divide(i,rows,c,v,    yes,no)
  #        yes, no = {}, {}
  #        for _,r in ipairs(rows) do
  #          push(c:holds(r[c.at], v) and yes or no, r) end
  #        return yes, no end
  def divide(i, rows, c, v):
    "Rows that hold c<=v (or c==v), and rows that do not."
    yes, no = [], []
    for r in rows:
      (yes if c.holds(r[c.at], v) else no).append(r)
    return yes, no

#-------------------------------------------------------- trees
def node(**kw):
  """A bare Tree, assembled rather than grown.

  Lua's `new(TREE,{..})` builds nodes two ways: recursively by
  Tree(), and field by field in leafed()/walk(). A class has
  one __init__, so that is the grower and this is the other.
  """
  t = Tree.__new__(Tree)
  t.at = t.v = t.yes = t.no = None
  vars(t).update(kw)
  return t

class Tree:
  """Take the champion cut, split yes/no, recurse.

  Y defaults to disty, so this is multi-objective optimization;
  hand it any Y and any accumulator and the same dozen lines do
  classification or regression instead.
  """

  # lua: function Tree(tbl,rows,Y,acc,    recurse)
  #        function recurse(rows,lvl,    ys,t,b,c,yes,no)
  #          ys = adds(map(rows, Y), acc())
  #          t  = new(TREE, {at=nil, v=nil, mu=ys:mid(), leafs=1,
  #                          here = tbl:clone(rows),
  #                          loss = ys.has and ys:div()
  #                                         or ys:mid()})
  #          t.val = t.loss
  #          if #rows >= 2*the.leaf and lvl < the.maxd then
  #            b = tbl:bestcut(rows, Y, acc, least())
  #            if b then
  #              c = tbl.cols.all[b[2]]
  #              yes, no = tbl:divide(rows, c, b[3])
  #              if #yes > 0 and #no > 0 then
  #                t.at, t.v = b[2], b[3]
  #                t.yes   = recurse(yes, lvl+1)
  #                t.no    = recurse(no,  lvl+1)
  #                t.val   = min(t.yes.val, t.no.val)
  #                t.leafs = t.yes.leafs + t.no.leafs end end end
  #          return t end
  #        Y = Y or tbl:Y(); acc = acc or Num
  #        return recurse(rows, 0) end
  def __init__(i, tbl, rows, Y=None, acc=None, lvl=0):
    Y = Y or tbl.Y()
    acc = acc or Num
    ys = adds([Y(r) for r in rows], acc())
    i.at = i.v = i.yes = i.no = None
    i.mu, i.leafs, i.here = ys.mid(), 1, tbl.clone(rows)
    # a Sym scores itself by entropy, a Num by its mean gap
    i.loss = ys.div() if hasattr(ys, "has") else ys.mid()
    i.val = i.loss
    if len(rows) >= 2*the.leaf and lvl < the.maxd:
      b = tbl.bestcut(rows, Y, acc, least())
      if b:
        c = tbl.cols.all[b[1]]
        yes, no = tbl.divide(rows, c, b[2])
        if yes and no:
          i.at, i.v = b[1], b[2]
          i.yes = Tree(tbl, yes, Y, acc, lvl+1)
          i.no = Tree(tbl, no, Y, acc, lvl+1)
          i.val = min(i.yes.val, i.no.val)
          i.leafs = i.yes.leafs + i.no.leafs

  # lua: function TREE.leafed(x)
  #        return new(TREE, {at=nil, mu=x.mu, loss=x.loss,
  #                     val=x.loss, leafs=1, here=x.here}) end
  def leafed(x):
    "This subtree, collapsed to one leaf."
    return node(mu=x.mu, loss=x.loss, val=x.loss,
                leafs=1, here=x.here)

  # lua: function TREE.walk(t,fun)
  #        if t.at == nil then return fun(t) end
  #        t.yes:sides(function(yes)
  #          t.no:sides(function(no)
  #            fun(new(TREE, {at=t.at, v=t.v, here=t.here,
  #                    yes=yes, no=no, val=min(yes.val,no.val),
  #                    leafs=yes.leafs+no.leafs})) end) end) end
  def walk(t):
    "Every pruning of this tree: each yes-pruning x each no-one."
    if t.at is None:
      yield t
      return
    for yes in t.yes.sides():
      for no in t.no.sides():
        yield node(at=t.at, v=t.v, here=t.here, yes=yes, no=no,
                   val=min(yes.val, no.val),
                   leafs=yes.leafs + no.leafs)

  # lua: function TREE.sides(t,fun)
  #        fun(t:leafed())
  #        if t.at ~= nil then t:walk(fun) end end
  def sides(t):
    "This tree as one leaf, then all of its prunings."
    yield t.leafed()
    if t.at is not None: yield from t.walk()

  # lua: function TREE.leaf(t,tbl,row,    c)
  #        while t.at do
  #          c = tbl.cols.all[t.at]
  #          t = c:holds(row[t.at], t.v) and t.yes or t.no end
  #        return t.mu end
  def leaf(t, tbl, row):
    "Walk a row to its leaf; that leaf's mean is the guess."
    while t.at is not None:
      c = tbl.cols.all[t.at]
      t = t.yes if c.holds(row[t.at], t.v) else t.no
    return t.mu

#--------------------------------------------- check your port
# 1. Sorting is what makes `here` the yes-side of a cut: the
#    rows with the smallest x ARE the rows with x <= v. Skip
#    the sort and `here` is just the first j rows in FILE
#    order, so "tot - here" still subtracts correctly but now
#    names a split that no test on x can produce -- while the
#    threshold attached to it builds a different split
#    entirely. Nothing crashes, and `least` keeps the LOWEST
#    claim, true or not, so a flattered cut wins. See test_sorted.
# 2. The floor on leaf size drops from 3 rows to 1, but at the
#    default --maxd=4 almost nothing follows: 14 leafs become
#    15 with one singleton, because depth, not the.leaf, stops
#    this tree. Lift the cap and it bites -- at --maxd=8, 71
#    leafs become 115 with 58 holding one row. That is
#    memorization: a one-row leaf has div() = 0, so val() reads
#    it as perfectly decided and the search is pulled toward
#    it, but its mu is one car's disty copied, not an estimate
#    -- a lookup entry, not a rule. See test_leaf1.
# 3. val is the MIN over the leaves, not an average, so pruning
#    changes it only if you cut the branch holding the best
#    leaf; every other branch collapses for free. 80 of the 256
#    prunings still score val 0.17, and the smallest needs 5
#    leafs instead of 14. Prefer that one: same claim, shorter
#    to read, so the model stays arguable. It keeps only the
#    path to the best leaf and folds every side subtree, big
#    (176 rows) or small, into one leaf. See test_prune.
# 4. Line 1 is the header, which is where you learn what better
#    even means: Lbs- is minimized, Acc+ and Mpg+ maximized.
#    Line 2 is the baseline to beat -- all 398 cars, d2h 0.53,
#    2970 lbs / 15.6 acc / 23.8 mpg. Line 3 is the better half,
#    since siblings print best-first, so the single most useful
#    test in the data is named right there: Volume <= 262 takes
#    299 cars to d2h 0.42 and 26.9 mpg. Ten seconds buys the
#    goals, the baseline, and the one question worth asking.
#    See test_top3.
#---------------------------------------------------- tree show
# ezr.lua keeps the printer in its own section, after the trees.
# Same split here, and for the same reason the Lua can do it:
# these are methods added to TREE after the fact. One row per
# node -- n, d2h, then each goal's mean under its own header.
# lua: function TREE.leaves(t,fun)
#        if t.at then t.yes:leaves(fun); t.no:leaves(fun)
#        else fun(t) end end
def leaves(t):
  "Every leaf below here, left to right."
  if t.at is not None:
    yield from t.yes.leaves()
    yield from t.no.leaves()
  else:
    yield t

# lua: function TREE.gstr(t)
#        return table.concat(map(t.here.cols.y, function(g)
#          return ("%9s"):format(show(g:mid())) end)) end
def gstr(t):
  "This node's goal means, as aligned columns."
  return "".join(f"{say(g.mid()):>9}" for g in t.here.cols.y)

# lua: function TREE.show(t,tbl,    lo,hi,recurse) ... end
def show(t, tbl):
  """Print the tree: one row per node, one column per goal.

  Siblings print lower mu first, so the best branch is always the
  one above, and the best and worst leaves are marked. That
  ordering is the whole XAI claim: ten seconds at the top of the
  page is the way to heaven.
  """
  def recurse(t, pre, txt):
    m = (UP if t.at is None and t.mu == lo else
         DOWN if t.at is None and t.mu == hi else " ")
    print(f"{m}{len(t.here.rows):4d} {t.mu:5.2f}"
          f"{t.gstr()}  {pre}{txt}")
    if t.at is not None:
      c = tbl.cols.all[t.at]
      label = lambda op: c.name + op + say(t.v)
      pre = pre + ("" if txt == "" else "|  ")
      a = [t.yes, " == " if hasattr(c, "has") else " <= "]
      b = [t.no, " ~= " if hasattr(c, "has") else " >  "]
      if b[0].mu < a[0].mu: a, b = b, a       # best branch first
      recurse(a[0], pre, label(a[1]))
      recurse(b[0], pre, label(b[1]))
  mus = [l.mu for l in t.leaves()]
  lo, hi = min(mus, default=inf), max(mus, default=-inf)
  print(f"{'n':>5} {'d2h':>5}"
        + "".join(f"{g.name:>9}" for g in t.here.cols.y))
  recurse(t, "", "")

Tree.leaves, Tree.gstr, Tree.show = leaves, gstr, show

#====================================================================== eg5
#------------------------------------------------------- labels
class Tbl5(Tbl4):
  """Week 4's table, plus a price on every goal.

  Until now every y cell arrived with the csv. Here a row may be
  born with "?" goals, and `model` is the oracle that fills them
  in -- one purchase per row, made inside disty.
  """

  # lua: function TBL.clone(i,rows,    u)
  #        u = adds(rows, Tbl5{i.cols.names})
  #        u.model = i.model
  #        return u end
  def clone(i, rows=None):
    "Same header, fresh summaries, same class, same oracle."
    # eg3's clone builds an Tbl3, which has no acquirer. Lua's
    # Tbl5{} carries every TBL method, so build whatever i is.
    u = type(i)([i.cols.names])
    u.model = i.model
    for row in (rows or []): u.add(row)
    return u

  # lua: function TBL.label(i,row,    f)
  #        f = i.model(map(i.cols.x,
  #              function(c) return row[c.at] end), #i.cols.y)
  #        for j, y in ipairs(i.cols.y) do
  #          row[y.at] = y:add(f[j]) end
  #        return row end
  def label(i, row):
    """Buy this row's goals. The model sees x cells only; the
    answers fold into the y summaries, so the ruler that disty
    measures with sharpens as the spending grows."""
    f = i.model([row[c.at] for c in i.cols.x], len(i.cols.y))
    for j, y in enumerate(i.cols.y):
      row[y.at] = y.add(f[j])
    return row

  #----------------------------------------------------- acquire
  # lua: function TBL.acquire(i,rows,cap,lab,lo,hi,
  #                           seen,more,new)
  #        seen = {}
  #        for _,r in ipairs(lab) do seen[r] = true end
  #        while #rows >= 2*the.leaf do
  #          more, new = min(the.more, cap - #lab), {}
  #          for _,r in ipairs(rows) do
  #            if seen[r] then push(new, r)
  #            elseif more > 0 then
  #              more, seen[r] = more - 1, true
  #              push(new, push(lab, r)) end end
  #          if #lab >= cap then return lab end
  #          rows = slice(keysort(rows, (i:poles(new, lo, hi))),
  #                     1, max(1, floor(the.keepf * #rows))) end
  #        return lab end
  def acquire(i, rows, cap, lab, lo=None, hi=None):
    """One sweep: label up to the.more new rows per round, then
    keep the the.keepf of the pool nearest the good pole.

    `seen` is keyed by identity, as Lua keys a table by reference:
    two cars with equal cells are still two purchases.
    """
    seen = {id(r) for r in lab}
    while len(rows) >= 2 * the.leaf:
      more, new = min(the.more, cap - len(lab)), []
      for r in rows:
        if id(r) in seen: new.append(r)
        elif more > 0:
          more -= 1
          seen.add(id(r))
          lab.append(r)
          new.append(r)
      if len(lab) >= cap: return lab           # budget spent
      project = i.poles(new, lo, hi)[0]   # lua's (...) keeps one
      rows = sorted(rows, key=project)[
               :max(1, floor(the.keepf * len(rows)))]
    return lab

  # lua: function TBL.acquirer(i,cap,    lab,lo,hi,t,b4)
  #        lab = {}
  #        while true do
  #          b4  = #lab
  #          lab = i:acquire(shuffle(i.rows), cap, lab, lo, hi)
  #          if #lab >= cap or #lab >= #i.rows or
  #             #lab == b4 then break end
  #          t = keysort(lab, i:Y())
  #          lo, hi = t[1], t[#t] end
  #        return keysort(lab, i:Y()) end
  def acquirer(i, cap):
    """Sweep until the budget is spent, every row is labelled,
    or a sweep buys nothing. Each restart is anchored at the best
    and worst labels so far, so it inherits all that was paid."""
    lab, lo, hi = [], None, None
    while True:
      b4 = len(lab)
      lab = i.acquire(shuffle(i.rows), cap, lab, lo, hi)
      n = len(lab)
      if n >= cap or n >= len(i.rows) or n == b4: break
      t = sorted(lab, key=i.Y())
      lo, hi = t[0], t[-1]
    return sorted(lab, key=i.Y())

  #----------------------------------------------------- holdout
  # lua: function TBL.holdout(i,how,
  #                rows,n,train,test,lab,t,top)
  #        how  = how or function(t2,cap)
  #                 return t2:acquirer(cap) end
  #        rows = shuffle(i.rows)
  #        n    = floor(#rows/2)
  #        train= slice(rows, 1, n)
  #        test = slice(rows, n+1)
  #        lab  = how(i:clone(train), the.budget - the.check)
  #        assert(#lab + the.check <= the.budget)
  #        t    = Tree(i, lab)
  #        top  = slice(keysort(test, function(r)
  #                 return t:leaf(i, r) end), 1, the.check)
  #        return keysort(top, i:Y())[1] end
  def holdout(i, how=None):
    """The honest score. Labels are bought on the train half only;
    a tree grown from them ranks the unseen test half, and the
    last the.check labels confirm the top of that ranking."""
    how = how or (lambda t2, cap: t2.acquirer(cap))
    rows = shuffle(i.rows)
    n = len(rows) // 2
    train, test = rows[:n], rows[n:]
    lab = how(i.clone(train), the.budget - the.check)
    assert len(lab) + the.check <= the.budget    # spend, counted
    t = Tree(i, lab)
    top = sorted(test, key=lambda r: t.leaf(i, r))[:the.check]
    i.checked = sorted(top, key=i.Y())
    return i.checked[0]

#====================================================================== eg6
#--------------------------------------------------- statistics
# Is that gap real, or is it noise? Three cheap tests, each
# asking a different question; `same` says yes only when all
# three agree. Every test takes SORTED lists.
# lua: function cohen(xs,ys,    x,y,n,m,sd)
#        x, y = adds(xs), adds(ys)
#        n, m = x.n, y.n
#        sd = sqrt(((n-1)*x:div()^2 + (m-1)*y:div()^2)/(n+m-2))
#        return abs(x.mu - y.mu) / (sd + TINY) end
def cohen(xs, ys):
  "Gap between the MEANS, in pooled standard deviations."
  x, y = adds(xs), adds(ys)
  n, m = x.n, y.n
  sd = sqrt(((n-1) * x.div()**2 + (m-1) * y.div()**2) / (n + m - 2))
  return abs(x.mu - y.mu) / (sd + TINY)

# lua: function ks(xs,ys,    nx,ny,d,p,q,v)
#        nx, ny  = #xs, #ys
#        d, p, q = 0, 0, 0
#        while p < nx and q < ny do
#          v = min(xs[p+1], ys[q+1])
#          while p < nx and xs[p+1] == v do p = p + 1 end
#          while q < ny and ys[q+1] == v do q = q + 1 end
#          d = max(d, abs(p / nx - q / ny)) end
#        return d / ((nx + ny) / (nx * ny)) ^ 0.5 end
def ks(xs, ys):
  """Widest gap between the two cdfs, in critical units: over
  1.36 means different at the 95% level. Two pointers walk the
  merged values once, so it is linear, not quadratic."""
  nx, ny = len(xs), len(ys)
  d = p = q = 0
  while p < nx and q < ny:
    v = min(xs[p], ys[q])
    while p < nx and xs[p] == v: p += 1
    while q < ny and ys[q] == v: q += 1
    d = max(d, abs(p / nx - q / ny))
  return d / ((nx + ny) / (nx * ny)) ** 0.5

# lua: function cliffs(xs,ys,    gt,lt,j,k)
#        gt, lt, j, k = 0, 0, 0, 0
#        for _, x in ipairs(xs) do
#          while j < #ys and ys[j+1] <  x do j = j + 1; k = j end
#          while k < #ys and ys[k+1] == x do k = k + 1 end
#          gt = gt + j; lt = lt + #ys - k end
#        return abs(gt - lt) / (#xs * #ys) end
def cliffs(xs, ys):
  """How lopsided the pairwise comparisons are; 0..1. j counts
  ys below x, k counts ys at or below x; both only advance, so
  the n*m pairs are tallied in n+m steps."""
  gt = lt = j = k = 0
  for x in xs:
    while j < len(ys) and ys[j] < x: j += 1; k = j
    while k < len(ys) and ys[k] == x: k += 1
    gt += j
    lt += len(ys) - k
  return abs(gt - lt) / (len(xs) * len(ys))

# lua: function same(xsort,ysort,Cohen,Ks,Cliffs)
#        return cohen( xsort,ysort) <= (Cohen  or .35)
#           and cliffs(xsort,ysort) <= (Cliffs or .195)
#           and ks(    xsort,ysort) <= (Ks     or 1.36) end
def same(xs, ys, Cohen=.35, Ks=1.36, Cliffs=.195):
  "No real difference only if all three tests agree."
  # `and` is lazy: the first test to say "different" ends it
  return (cohen(xs, ys) <= Cohen
          and cliffs(xs, ys) <= Cliffs
          and ks(xs, ys) <= Ks)

# lua: function ranks(d,big,    mid,dd,sign,out,win,rank,best)
#        mid = function(t) return t[floor(#t / 2) + 1] end
#        dd  = {}; for k,v in pairs(d) do dd[k] = sorted(v) end
#        sign = big and -1 or 1
#        out, win, rank, best = {}, {}, -1, nil
#        for _, k in ipairs(keysort(keys(dd),
#                      function(k) return sign*mid(dd[k]) end)) do
#          if best == nil or not same(dd[best], dd[k]) then
#            rank, best = rank + 1, k end
#          if rank == 0 then win[1+#win] = k end
#          out[k] = rank end
#        return {winners=win, ranks=out} end
def ranks(d, big=False):
  """Treatments by median, best first. A new rank starts only
  when a treatment is not `same` as the head of the current
  rank; ties share it. Rank 0 is the set of winners."""
  mid = lambda t: t[len(t) // 2]
  dd = {k: sorted(v) for k, v in d.items()}
  sign = -1 if big else 1
  out, win, rank, best = {}, [], -1, None
  # keys sorted first, then stably by median: ties go by name
  for k in sorted(sorted(dd), key=lambda k: sign * mid(dd[k])):
    if best is None or not same(dd[best], dd[k]):
      rank, best = rank + 1, k
    if rank == 0: win.append(k)
    out[k] = rank
  return o(winners=win, ranks=out)

#------------------------------------------------- rows vs rows
class Tbl(Tbl5):
  "Week 5's table, plus row-vs-row domination and a grader."

  # lua: function TBL.dominates(i,r1,r2,    d1,d2,better,worse)
  #        if i.model then i:disty(r1); i:disty(r2) end
  #        better, worse = false, false
  #        for _,y in ipairs(i.cols.y) do
  #          d1 = abs(y:norm(r1[y.at]) - y.heaven)
  #          d2 = abs(y:norm(r2[y.at]) - y.heaven)
  #          if d1 < d2 then better = true end
  #          if d1 > d2 then worse  = true end end
  #        return better and not worse end
  def dominates(i, r1, r2):
    "r1 no worse on every goal, better on at least one."
    if i.model: i.disty(r1); i.disty(r2)      # buy goals if needed
    better = worse = False
    for y in i.cols.y:
      d1 = abs(y.norm(r1[y.at]) - y.heaven)
      d2 = abs(y.norm(r2[y.at]) - y.heaven)
      if d1 < d2: better = True
      if d1 > d2: worse = True
    return better and not worse

  # lua: function TBL.wins(i,rows,    ys,lo,b4)
  #        ys = sorted(map(rows or i.rows, i:Y()))
  #        lo, b4 = ys[1], ys[floor(#ys/2)+1]
  #        return function(r)
  #          return max(-100, min(100,
  #            100*(1 - (i:disty(r)-lo) / (b4-lo+TINY)))) end end
  def wins(i, rows=None):
    "Grader: 100 = the pool's best row, 0 = its median row."
    ys = sorted(map(i.Y(), rows or i.rows))
    lo, b4 = ys[0], ys[len(ys) // 2]
    return lambda r: max(-100, min(100,
      100 * (1 - (i.disty(r) - lo) / (b4 - lo + TINY))))

