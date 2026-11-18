-- trace.lua LIBDIR MODULE CSV SEED [stable]: print a trace of the library's answers on one file.
local libdir, modname, file, seed, mode = arg[1], arg[2], arg[3], tonumber(arg[4]), arg[5]
package.path = libdir .. "/?.lua;" .. package.path
if mode == "stable" then                       -- make table.sort stable, so ties are ordered as in Python
  table.sort = function(t, lt)
    lt = lt or function(a, b) return a < b end
    for i = 2, #t do
      local v, j = t[i], i - 1
      while j >= 1 and lt(v, t[j]) do t[j + 1] = t[j]; j = j - 1 end
      t[j + 1] = v
    end
  end
end
local ezr = require(modname)
local the = ezr.the
the.budget = 12
local function f(x)
  if type(x) == "number" then return string.format("%.9g", x) end
  return tostring(x)
end
local function out(tag, t)
  local u = {tag}
  for i = 1, #t do u[#u + 1] = f(t[i]) end
  print(table.concat(u, " "))
end
local tbl = ezr.Tbl(ezr.csv(file))
local ix = {}
for i, r in ipairs(tbl.rows) do ix[r] = i - 1 end
local function ids(rows) local u = {}; for i, r in ipairs(rows) do u[i] = ix[r] end; return u end

out("rows", {#tbl.rows, #tbl.cols.x, #tbl.cols.y})
for _, c in ipairs(tbl.cols.all) do out("col", {c.at - 1, c.name, c.has and "sym" or "num", c.n, c:div()}) end
for _, c in ipairs(tbl.cols.all) do if not c.has then out("mid", {c.at - 1, c:mid()}) end end
local tot = 0
for i, r in ipairs(tbl.rows) do
  local d = tbl:disty(r); tot = tot + d
  if i <= 25 then out("disty", {i - 1, d}) end
end
out("disty-sum", {tot})
tot = 0
for i = 1, math.min(60, #tbl.rows - 1) do
  local d = tbl:distx(tbl.rows[i], tbl.rows[#tbl.rows - i + 1]); tot = tot + d
  if i <= 10 then out("distx", {i - 1, d}) end
end
out("distx-sum", {tot})

ezr.srand(seed)
local r5 = {}; for i = 1, 5 do r5[i] = ezr.rand() end; for i = 1, 5 do r5[5 + i] = ezr.rand(100) end
out("rand", r5)
out("shuffle", ezr.shuffle({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}))
out("some", ezr.some({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 4))

ezr.srand(seed)
local lo, hi, a, b = tbl:halve()
out("halve", {ix[lo], ix[hi], #a, #b})
out("halve-lo", ezr.slice(ids(a), 1, 30))
out("halve-hi", ezr.slice(ids(b), 1, 30))

ezr.srand(seed)
local root = ezr.Node(tbl)
local sizes = {}
local poles = {}   -- every split's two poles, top down, good half first
local function visit(n)
  if n.lo then poles[#poles + 1] = ix[n.a]; poles[#poles + 1] = ix[n.b]; visit(n.lo); visit(n.hi)
  else sizes[#sizes + 1] = #n.here.rows end end
visit(root)
out("node-leaves", sizes)
out("node-poles", poles)
local where = {}
for i = 1, math.min(40, #tbl.rows) do where[i] = #root:leaf(tbl.rows[i]).here.rows end
out("node-leaf-of", where)

for _, budget in ipairs{12, 30} do
  ezr.srand(seed)
  local lab = tbl:acquirer(budget)
  out("acquirer" .. budget, ids(lab))
end

ezr.srand(seed)
local lab = tbl:acquirer(30)
local function dump(tag, tree)
  local lines = {}
  local function go(n)
    if n.at then lines[#lines + 1] = (n.at - 1) .. ":" .. f(n.v) .. ":" .. #n.here.rows .. ":" .. f(n.mu); go(n.yes); go(n.no)
    else lines[#lines + 1] = "leaf:" .. #n.here.rows .. ":" .. f(n.mu) end
  end
  go(tree); out(tag, lines)
end
local t1 = ezr.Tree(tbl, lab)
dump("tree30", t1); out("tree30-stats", {t1.leafs, t1.val, t1.loss})
local guess = 0
for _, r in ipairs(tbl.rows) do guess = guess + t1:leaf(tbl, r) end
out("tree30-guess-sum", {guess})
local n, leafs, best = 0, 0, math.huge
t1:walk(function(p) n = n + 1; leafs = leafs + p.leafs; best = math.min(best, p.val) end)
out("tree30-walk", {n, leafs, best})
t1:show(tbl)
local first = ezr.slice(tbl.rows, 1, 200)
local t2 = ezr.Tree(tbl, first)
dump("tree200", t2); out("tree200-stats", {t2.leafs, t2.val})
t2:show(tbl)
local klass = tbl.cols.x[1]
local t3 = ezr.Tree(tbl, first, function(r) return tostring(r[klass.at]) end, ezr.Sym)
out("treesym-stats", {t3.leafs, t3.val, t3.loss, tostring(t3.mu)})

local W = tbl:wins()
local w = {}; for i = 1, 12 do w[i] = W(tbl.rows[i]) end
out("wins", w)
ezr.srand(seed)
local hs = {}
for i = 1, 4 do hs[i] = ix[tbl:holdout()] end
out("holdout", hs)

-- the label hook: goals start unknown and are bought from a model
local names, rows2, truth = tbl.cols.names, {}, {}
rows2[1] = names
for i, r in ipairs(tbl.rows) do
  local c = {}; for j = 1, #r do c[j] = r[j] end
  local g = {}
  for _, y in ipairs(tbl.cols.y) do g[#g + 1] = r[y.at]; c[y.at] = "?" end
  local k = {}; for _, x in ipairs(tbl.cols.x) do k[#k + 1] = tostring(r[x.at]) end
  truth[table.concat(k, ",")] = g
  rows2[#rows2 + 1] = c
end
local t4 = ezr.Tbl(rows2)
local ix2 = {}; for i, r in ipairs(t4.rows) do ix2[r] = i - 1 end
local calls = 0
t4.model = function(xs, ny)
  calls = calls + 1
  local k = {}; for i, v in ipairs(xs) do k[i] = tostring(v) end
  return truth[table.concat(k, ",")]
end
ezr.srand(seed)
local lab4 = t4:acquirer(12)
local u = {}; for i, r in ipairs(lab4) do u[i] = ix2[r] end
out("label-acquirer", u)
local known = 0
for _, r in ipairs(t4.rows) do if r[t4.cols.y[1].at] ~= "?" then known = known + 1 end end
out("label-counts", {calls, known, t4.cols.y[1].n})

-- summaries: add, forget, subtract
local nn = ezr.adds({3, 1, 4, 1, 5, 9, 2, 6})
out("num", {nn.n, nn.mu, nn:div(), nn:norm(4), nn:dist(1, 9), nn:dist("?", 9)})
nn:add(9, -1); out("num-less", {nn.n, nn.mu, nn:div()})
local part = ezr.adds({3, 1, 4}); local rest = ezr.adds({3, 1, 4, 1, 5, 9, 2, 6}) - part
out("num-sub", {rest.n, rest.mu, rest:div()})
local s = ezr.adds({"a", "b", "a", "c", "a", "?"}, ezr.Sym())
out("sym", {s.n, s:mid(), s:div(), s:dist("a", "b"), s:dist("a", "a")})
local s2 = s - ezr.adds({"a", "b"}, ezr.Sym()); out("sym-sub", {s2.n, s2:div()})
local copy = tbl:clone(ezr.slice(tbl.rows, 1, 50))
copy:sub(copy.rows[7]); copy:sub(copy.rows[1])
out("tbl-sub", {#copy.rows, copy.cols.y[1].n, copy.cols.y[1].mu, copy.cols.y[1]:div()})
out("show", {ezr.show(3.14159), ezr.show(15.0), ezr.show({1, 2.5, "a"}), ezr.show(0.005), ezr.show(-2.675)})

-- statistics
ezr.srand(seed)
local res = {}
for _, shift in ipairs{0, 0.4, 2, 5} do
  local xs, ys = {}, {}
  for i = 1, 40 do xs[i] = ezr.rand() * 10 end
  for i = 1, 40 do ys[i] = ezr.rand() * 10 + shift end
  table.sort(xs); table.sort(ys)
  out("stats" .. shift, {ezr.cohen(xs, ys), ezr.ks(xs, ys), ezr.cliffs(xs, ys), ezr.same(xs, ys)})
  res["t" .. shift] = ys
end
local rk = ezr.ranks(res)
out("ranks-winners", rk.winners)
out("ranks", {rk.ranks.t0, rk.ranks["t0.4"], rk.ranks.t2, rk.ranks.t5})
rk = ezr.ranks(res, true)
out("ranks-big", {rk.ranks.t0, rk.ranks["t0.4"], rk.ranks.t2, rk.ranks.t5})
