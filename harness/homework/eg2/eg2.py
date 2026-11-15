#!/usr/bin/env python3 -B
"""
eg2.py: tables, distance, gap to heaven. A port of ezr-eg2.lua.

USAGE: python3 eg2.py [--key=val ...] [test ...]

OPTIONS: (defaults below are parsed into `the`):
  --file   data file             = data/auto93.csv
  --seed   random seed           = 1234567891
  --round  decimals shown        = 2
  --p      minkowski coefficient = 2
  -h       print this help
"""
import csv as _csv, os, re, sys; sys.dont_write_bytecode = True
from types import SimpleNamespace as o

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eg0"))
sys.path.insert(0, os.path.join(HERE, "..", "eg1"))
from rand import rand, srand
from eg1 import Num, Sym, say, thing, TINY

def settings(doc):
  pat = r"--(\w+)\s+[^=\n]*=\s*(\S+)"
  return o(**{k: thing(v) for k,v in re.findall(pat, doc)})

def cells(file):
  "Stream a csv, coercing each cell. Bare paths sit here."
  if not os.path.exists(file):
    file = os.path.join(HERE, file)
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

class Tbl:
  "Rows plus the column summaries those rows built."

  # lua: function Tbl(src)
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

#--------------------------------------------------- check your port
# 1. All six "?" sit in HpX (horsepower). A trailing "X" means
#    ignore, so Cols never puts it in .x, and distx only folds
#    .x. NUM.dist("?","?") is 1 too; if HpX were an x column,
#    a row compared to itself would not be zero.
# 2. Num.__init__: i.heaven = 0 if name.endswith("-") else 1
#    "Lbs-" matches, "Acc+" does not. One line, from last week.
# 3. p=1: near 0.02 far 0.81. p=4: near 0.06 far 0.84. The
#    p-norm heads toward max-norm as p grows, so small per-
#    column gaps vanish (0.1**4 is 0.0001; 0.8**4 is 0.41)
#    and the folded number is pulled toward the single worst
#    column. Near moves more; far is already large everywhere.
# 4. disty reads the y cells -- Lbs, Acc, Mpg -- which next
#    week are labels you pay for. ML is for ranking when you
#    cannot afford to know every row's goals.

#-------------------------------------------------------------------- demos
def test_distx():
  "gaps between rows: self, near, far"
  t = Tbl(cells(the.file))
  d = lambda a, b: t.distx(a, b)
  print(say(dict(self=d(t.rows[0], t.rows[0]),
                 near=d(t.rows[0], t.rows[1]),
                 far =d(t.rows[0], t.rows[397]))))
  assert d(t.rows[0], t.rows[0]) == 0
  assert d(t.rows[0], t.rows[1]) < d(t.rows[0], t.rows[397])

def test_disty():
  "sort rows by gap to heaven; ends shown"
  t = Tbl(cells(the.file))
  d = t.Y()
  rows = sorted(t.rows, key=d)
  n = len(rows)
  for at, r in enumerate(rows, 1):
    if at <= 3 or at > n - 3:
      print(f"{d(r):.3f}  {say(r)}")
    elif at == 4: print("...")
  assert d(rows[0]) <= d(rows[-1])

def test_laws():
  "100 random probes of four distance laws"
  t = Tbl(cells(the.file))
  for _ in range(100):
    a = t.rows[rand(len(t.rows)) - 1]   # lua is 1-based
    b = t.rows[rand(len(t.rows)) - 1]
    assert t.distx(a, a) == 0
    assert t.distx(a, b) == t.distx(b, a)
    v = t.distx(a, b)
    assert 0 <= v <= 1
    v = t.disty(a)
    assert 0 <= v <= 1
  print("100 rounds, 4 laws: ok")

def test_p():
  "check 3: --distx at p=1 and p=4"
  t = Tbl(cells(the.file))
  d = lambda a, b: t.distx(a, b)
  a, b, z = t.rows[0], t.rows[1], t.rows[397]
  for p in (1, 2, 4):
    the.p = p
    print(say(dict(p=p, self=d(a, a), near=d(a, b), far=d(a, z))))
  the.p = 2

def test_egs():
  "list this week's demos"
  for k, f in sorted(EGS.items()):
    print(f"{k:<10} {f.__doc__ or ''}")

def test_all():
  "all the demos; fail if any of them do"
  bad = 0
  for k, f in sorted(EGS.items()):
    if k in ("all", "egs", "repl"): continue
    srand(the.seed)
    try: f()
    except Exception as e: bad += 1; print(f"FAIL {k}: {e}")
  print(f"failures: {bad}")
  assert bad == 0

def main(funs):
  if "-h" in sys.argv: return print(__doc__)
  for a in sys.argv[1:]:
    if a[:2]=="--" and "=" in a:
      k,v = a[2:].split("=",1)
      if k in vars(the): setattr(the, k, thing(v))
  import eg1; eg1.the.round = the.round   # say() reads eg1's the
  for a in sys.argv[1:]:
    if (n := "test_"+a) in funs:
      srand(the.seed); funs[n]()

the = settings(__doc__)
EGS = {k[5:]: v for k, v in list(globals().items()) if k.startswith("test_")}

if __name__=="__main__": main(globals())
