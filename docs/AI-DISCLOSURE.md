# AI disclosure

What an LLM wrote, what we wrote, and which of its errors we caught. Kept
current as the project runs; the report's disclosure section is drawn from
this file.

"LLM (Claude Code)" below is Anthropic's coding assistant, which we used
as a helper. Treatments T1 to T6 were written by Claude Sonnet 5.5, from
the same vendor, through `claude -p`.

## Provenance

| Part | Written by | Status |
|---|---|---|
| `machine/` (the hand-written ladder, treatment T7, tags `step1`–`step10`, `xfer2`, `xfer3`) | Greg Neighbors and Taylor Brown, by hand, in the `ladder-sandbox` branch (#61 to #76). Greg and Taylor wrote rung 1 together (Taylor the starting files, Greg the rework); Taylor wrote rungs 9 and 10, with no LLM; Greg wrote rungs 2 to 8, the three revisions and the two transfers. Parts are adapted from course homework code we wrote ourselves | finished. No LLM wrote or edited a line in this folder, and none generated code for us to type in. An LLM (Claude Code) answered questions we asked it, in words. Some of those questions it answered with a side experiment: which picker to use in choose (rung 7, #68), how many inputs fix should change (rung 8, #69), the three revisions, and spot's second method. The LLM wrote the code for each experiment itself. That code was never in `machine/` and is not in this repository; the LLM reported what it found and we decided what to write. On Greg's instruction it copied the finished commits onto `main` (`git cherry-pick -x`, #77) and created the 13 tags, 2026-11-26. Each copied commit names the commit it came from, and `machine/` on `main` was compared with the sandbox's and is identical |
| `docs/requirements.md` | drafted by an LLM (Claude) from the data | approved by the lecturer by email on 2026-11-08, see `docs/approval.md` (#9). Added to this repository on 2026-11-13. Finalized by Taylor Brown on 2026-11-15 for #8, with an LLM (Claude Code) checking the asks, glossary and figures against the data. One ask outside asks 1 to 10 was reworded then |
| `docs/approval.md` | Taylor Brown | the record of the lecturer's approval |
| `docs/t7-design.md` | Greg Neighbors, by hand, 2026-11-15 | the plan and prediction for T7, written before any ladder code |
| `PREREG.md` | drafted by an LLM (Claude Code, Nov 13) from the assignment and our design decisions; hypotheses copied verbatim from the assignment. The LLM also drafted the wording of the known limits in section 5 and of sections 7 and 8, from rules we chose (Greg for section 7, Taylor for section 8), and in section 9 the "Quality at each tag" paragraph (Nov 16) from a decision by Greg. The changes of 2026-11-26 (the paragraph at the top, "How it was built" in section 9, section 10) were drafted by the LLM on Greg's instruction | the rules are ours; the wording is LLM-drafted and reviewed by Greg. The draft notes were removed on 2026-11-26, after the trials (#82) |
| `GOALPOSTS.md`, this file | LLM (Claude Code) wrote the headers and this table. It drafted each row of `GOALPOSTS.md` with the change the row logs, including the rows of 2026-11-24 to 2026-11-27, and this file's update of 2026-11-28 | the decisions logged are ours. The LLM worded the rows, including the reason given in each; we read each row before it was merged |
| `harness/ladder.py`, `harness/score.py`, `harness/checks.py`, `harness/aggregate.py`, `harness/reexec.py`, `harness/t7.py`, `harness/check_ezr.py`, `harness/ezr-lua/trace.lua`, `harness/ezr-lua/trace.py` | LLM (Claude Code, Nov 13), ported from the instrument in an earlier private repository that this one replaced (also LLM-written, Nov 11). It was built from build instructions that we wrote and the LLM edited | instrument code: it measures the experiment and is not part of any treatment |
| `harness/semantic.py` (the client measures) | LLM (Claude Code, Nov 24). We asked for each skill to be measured in the client's own units beside a baseline. The LLM proposed the measures and baselines; we reviewed and approved them. It set the pass line at ten wins in ten by default (error 8); we reset it to eight | instrument code; reads the saved answers, makes no model calls, changes no score |
| `harness/demo.py`; in `harness/t7.py`, taking `main.py` as the ladder's entry file | LLM (Claude Code, Nov 27; #83, #81) | instrument code; no score changes |
| `harness/stats.py` | LLM port, line for line, of the course's `same` in `ezr.lua` | instrument code |
| `harness/ezr-lua/ezr.lua`, `harness/ezr-lua/ezr-lib.lua`, `harness/ezr-lua/auto93.csv` | Tim Menzies, for the course (MIT licence); copied byte for byte | the original library and its sample data; reference only, not used by any trial |
| `harness/ezr-lua/ezr-verbose.lua` | a long-hand rewrite of `ezr.lua` by Taylor Brown, written by hand; an LLM (Claude, in the claude.ai chat) suggested the long-hand names and wrote or polished the comments | what the first `harness/ezr.py` (Nov 15) was ported from; `harness/check_ezr.py` still runs against it |
| `harness/ezr.py` | LLM (Claude Code, Nov 17): a straight port of `ezr.lua` to Python, one function at a time; `budget` set to 12. It replaced an LLM port of `ezr-verbose.lua` (Nov 15) | the library given to T5 and T6. Checked by `harness/check_ezr.py`, which runs the Lua and the Python on the same data and seeds: 40 runs, about 6,600 lines, none differing except where Lua's own dictionary order is undefined |
| `harness/tests/`, `tests/` | LLM (Claude Code) | tests of the instrument, and behavior-only tests of the ladder. The ladder's 30 tests were written on 2026-11-13, before any rung, and each rung was built until its tests passed. They check the form of an answer, not its score |
| `harness/README.md`, `requirements.txt`, `.gitignore` | LLM (Claude Code) | tooling |
| `data/make_samples.py`, the Data section of `README.md` | LLM-drafted, run and committed by Greg | tooling |
| The rest of `README.md` (what is where, demos, reproduce) | LLM (Claude Code, Nov 27), after it ran every command on a fresh clone | read by Greg before merging (#83) |
| `trials/**` | the six LLM treatments T1–T6, through `claude -p`: 180 trials, 1,800 scripts | the experiment's subject matter; never edited by hand. Failed steps are kept and counted |
| `results/**` | written by the harness (`t7.py`, `aggregate.py`, `semantic.py`), run by an LLM (Claude Code) on Greg's instruction | generated; not edited by hand. Regenerated on a fresh clone on 2026-11-27 with no difference beyond one value's fourteenth decimal place |
| Commit messages and pull request texts outside the ladder; the tag messages | LLM (Claude Code) drafted most of them, and we read each before it was merged. Taylor wrote his own. The commit messages in the ladder sandbox were written by hand. For #75 to #83 the LLM also ran the push, merge and tag commands, each after Greg read the text and said go | repository housekeeping |
| The report and the slides (`report/`) | drafted, and revised at our direction, by an LLM (Claude Code) from `results/`, along with the figure scripts and the counts and costs quoted | edited by us. The LLM checked each number against `results/` on 2026-11-28 and found three errors, since corrected; we read both in full, and Taylor's review of 2026-11-28 found three more (error 12). A slide-by-slide read the same day found two more in the slides (error 13). On 2026-11-29 we went through the report section by section against the assignment and reworded it |
| The reading of the generated scripts quoted in the report (what plain Python built, which scripts import their earlier ones) | an LLM (Claude Code) read the scripts without running them | we checked nine scripts and the import counts by hand |


## LLM errors caught

Add one line per error as it is found, with the date, where it was, and how
it was caught. (The assignment: "zero caught errors reads as zero checking.")

1. 2026-11-13, earlier instrument, `score.py` `pick_quality`: a row's rank
   was its position in a sorted list, so rows tied for best scored unevenly
   (in smells, 100 rows tie for best). Caught in review of the build
   instructions against the data; replaced by a tie-aware rank.
2. 2026-11-13, build instructions, revision 2: the harness was to name the
   rows for justify and fix in the prompt's output note. A generated script
   would then hold the best-ranked row's number, and the reuse arms (T2,
   T4, T6) would read it out of that file when writing choose and race,
   while the no-reuse arms could not. Caught in review of the instructions,
   before any code was written. Row numbers now reach a script only as
   command-line arguments; none is in a prompt or a saved script, and
   `harness/tests` checks this.
3. 2026-11-13, `harness/score.py`, spot in smells: the harness planted five
   rows built by taking each input from a different real row. Every value
   in such a row is ordinary, so the rows were not strange; the real data
   holds more extreme methods. Caught by the shakedown: all six scripts
   scored 0, and none of four standard outlier measures ranked a planted
   row in the top 5 of 450. A planted row is now a copy of a real row with
   8 inputs set far above the column's largest value, and `harness/tests`
   checks that two plain measures find all five. The six saved scripts,
   re-run on the new files with no new LLM call, score 0.0 to 1.0 (mean
   0.6); the other 54 steps reproduce their scores.
4. 2026-11-13, `docs/requirements.md`, xomo notes: said `AAX` and `PRX` are
   ignored, but the data header, `harness/README.md` and `harness/tests`
   show that `BX` is ignored too. Caught in the #8 review by checking the
   doc against the data file. Corrected, with each column's correlation to
   the four outcomes.
5. 2026-11-17, `harness/ezr.py`, the straight port of `ezr.lua` (written by
   an LLM): the port copied the Lua's naming, where `NUM`, `SYM` and `TBL`
   are the classes and `Num`, `Sym` and `Tbl` are functions that build
   them. In Python the natural test `isinstance(c, Num)` then raises an
   error, because `Num` is a function. The port's checker did not catch
   this: it compares output with the Lua, line for line, and all 6,578
   lines matched. Caught by reading a failed step in the three-domain
   sample (deeparch, T5, flow), whose script made exactly that test. The
   sample was a labelled pretest, not a trial, so no trial data is
   affected. Fixed 2026-11-18, before `step0`: each pair is now one Python
   class named `Num`, `Sym`, `Tbl` and so on, with the upper-case names
   kept as other names for the same classes. The new file gives the same
   output as the old one and as the Lua. While checking the fix, a second
   gap in the checker was found and closed: it compared only the leaf sizes
   of the cluster tree, so a port that built the two halves in the wrong
   order would have passed; it now compares the two poles of every split.
6. 2026-11-24, a summary of results given to Greg and Taylor by an LLM
   (Claude Code): it said five of the six LLM arms did worse on choose in
   xomo than picking at random. That came from averaging three trials,
   where one bad trial moves the mean. Caught by Greg and Taylor asking how
   the figure was made, and by reading the trials one by one. Not in the
   report.
7. 2026-11-24, a check proposed by an LLM: run the label check that choose
   has on race as well. The ask for race makes that check impossible,
   because race must label rows for three pickers, not one. Caught when the
   check was specified against the ask, before any code was written. The
   report lists race's label budget as unverified.
8. 2026-11-24, `harness/semantic.py`: the LLM set the pass line for a
   client measure at ten wins in ten trials without being asked, at the
   three-trial stage, and kept it when the trials went to ten. One lost
   trial then failed a skill. Caught on 2026-11-26 by Greg and Taylor
   reading the pass counts. Now eight wins in ten, chosen after seeing the
   counts under both lines; both are in `GOALPOSTS.md`.
9. 2026-11-26, the LLM's write-up of the client measures: it reported where
   T7 passed and did not point out where T7 missed (fix in deeparch, for
   one) until Greg and Taylor asked. The report and the slides now show the
   misses.
10. 2026-11-26, text an LLM drafted for `PREREG.md`, the report and a
    slide: it said the client measures were written after the ladder was
    finished. The commit dates show they were written after rungs 1 to 8
    and before rungs 9 and 10. Caught by checking the dates in `git log`;
    corrected in all three before `PREREG.md` was merged.
11. 2026-11-27, `harness/t7.py` (written by an LLM): it looked for a single
    `.py` file in `machine/`. The ladder is two files, so the ladder's 30
    tests failed on a fresh clone unless a variable was set, and the LLM's
    own runs had always set it. Caught by running the tests on merged
    `main` with nothing set. The harness now takes `main.py` (#81); no
    score changed.
12. 2026-11-28, the report and the slides (LLM-drafted): three statements
    caught by Taylor Brown in review. "Eleven to fourteen times the tokens"
    compared both `ezr` arms with T1; like for like it is eleven times
    without reuse (T5 against T1) and 2.8 times with it (T6 against T2).
    "All 90 of T1's scripts" gave one domain's count; T1 has 300. And the
    answer T1 to T4 gave to certify on deeparch was called "wrong", though
    `docs/requirements.md` itself says batch size barely moves the bill;
    the report now says which answer the scorer takes as right and what the
    counts would be otherwise. All corrected the same day.
13. 2026-11-28, the slides (LLM-drafted): two statements about certify on
    deeparch. One slide's footer left certify out of its table as a
    "near-tie"; it is the sharpest split in the table (T1 to T4 answer one
    way in all ten trials, T5 to T7 the other). Another slide still said
    T1 to T4 were "wrong", the wording corrected in the report under
    error 12. Caught when Greg read the deck slide by slide and had an LLM
    (Claude Code) check each slide against the data and the report. Both
    corrected the same day.
