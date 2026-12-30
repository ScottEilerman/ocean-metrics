# Checks and the verdict

A check judges something about a run or its inputs: NaN in the output, a value out of
range, a forcing field that stopped changing. Every check reports what it found the
same way, as check records, and a suite run gives one verdict from all of them. A
workflow such as a C-Star workplan reads the verdict to decide whether a run goes on.

## Check records

[`om.health`, `om.rivers` and `om.input_health`](run-health.md) each return their
findings as records:

```python
import ocean_metrics as om
from ocean_metrics import checks

h = om.health("my_run")
records = h.checks()
checks.verdict(records)        # "pass", "info", "report", "unevaluated" or "stop"
for r in records:
    if r.level != "pass":
        print(checks.describe(r))
```

A record ({class}`~ocean_metrics.checks.CheckRecord`) has these fields:

| Field | What it holds |
|---|---|
| `id` | the check that made it: `health.range`, `inputs.nonfinite`, `rivers.placement` |
| `source` | what it read: a catalog source, a file or a folder |
| `quantity` | the variable judged (`temp`, `KE`, `river_volume`), or `(all)` |
| `value` | the number judged: a share of cells in percent, a count, a ratio, a smallest or largest value. `None` when the check has no number; a NaN is kept as `None` and makes the record `unevaluated`, unless its check said `stop` |
| `where` | where the finding is, such as `time`, `lon`, `lat`, `depth` of the worst case; for a [smallest or largest value](run-health.md#smallest-and-largest-values), its place |
| `when` | the window the check covered, `start/end`; for a smallest or largest value, its restart's time |
| `limit` | the limit that judged it, with its `basis` (why that number) |
| `level` | `pass`, `info`, `report`, `stop`, or `unevaluated` |
| `cause` | why an `unevaluated` record has no verdict: `not_due`, `fault`, or `None` (see [Levels and the verdict](#levels-and-the-verdict)) |
| `message` | what was found, in words |

A check also writes a `pass` record for each variable it looked at and found nothing
wrong with, so "checked and fine" is never confused with "not checked".

## Levels and the verdict

| Level | Means |
|---|---|
| `pass` | checked, within its limit |
| `info` | worth knowing, not wrong (a forcing field that is constant everywhere) |
| `report` | outside the report limit: someone should look |
| `stop` | outside the stop limit: a run that gates on its checks should not go on |
| `unevaluated` | the check could not say: its value was NaN, its data could not be read, or the page failed |

The verdict is the worst level of all records, in the order `pass`, `info`, `report`,
`unevaluated`, `stop`. A check that could not say anything is never a pass. What an
`unevaluated` record does to a run is for the workflow that reads it to decide, by its
`cause`.

An `unevaluated` record's `cause` says why there is no verdict, so a workflow that gates
on the records can tell "not yet" from "broken":

| `cause` | Means |
|---|---|
| `not_due` | the files were read, and the check needs more records, segments, or time than they hold so far; the message says what it has and what it needs |
| `fault` | nothing could be judged: the files are missing, empty, unreadable, or hold no usable records, or the check failed (it could not be imported, raised, or returned no records) |
| `None` | the check ran and could not say, for any other reason: a NaN value, no limit, a log cut short |

Only an `unevaluated` record has a cause, and a value that is NaN is never `not_due`.

C-Star's gated `ocean_metrics` step is what reads `cause`: it fails on `fault`, goes on
past `not_due`, and lets its `stop_on_unevaluated` setting decide the rest. The verdict
words, `counts`, and exit codes are the same whatever the cause, and a `checks.json`
from an older version has no `cause` key.

These are `not_due`:

- [Days in silent and slow cells](cdr-lite.md#late-days): for `late_days`, a release that has not
  begun by the last window of the output. `surface_factor` gives no record for a release
  that has not begun at a restart, and one `(all)` record, `not_due`, if none has begun at
  any.
- [The part with the wrong sign](cdr-lite.md#wrong-sign) of a release that nothing is added
  to yet at a restart.
- A health page whose `time:` window starts after the run's last record. The page still
  does not draw, so the exit code counts it. A segment that wrote nothing, or a wrong
  `reference_date`, looks the same, so list each segment's files as a glob of its own
  rather than rely on the window.
- A sudden-step check of fewer than 4 restarts, unless its window ends before the last
  restart, so that later output cannot fill it (no cause). A source or file list that
  can never hold 4 stays `not_due` for good.
- `salinity.rise` while the whole source spans less than 27 days.
- `tides_at_gauges` while the record is unbroken and shorter than `min_days`, unless `end`
  says how far the run should have gone.
- A month of `sst` with too few matched days, while the source ends in that month, every
  day of it so far is matched, and the days left in it can still make up the rest.
  With `window_means`, while the source ends in that month, every window of it is
  matched, and the only days in no window are those after the last one.
- A month of `surface_monthly` that the source ends in, with every day of it so far there
  once. A month that the product lacks (for the bias), or in which `vapor_source` lags the
  source, is a `fault` all the same.
- A month or year of `salt_restoring` that the source ends in, with every day of it so far
  there once. With daily means, one that the target does not cover is a `fault` all the
  same. With `window_means`, the only days in no window must be those after the last one,
  and for a year no window may lie over its beginning. A year that the target does not cover
  is then a `fault` all the same; of a month, the target need cover only the days of its
  windows so far.
- A month of `monthly_difference` when the only days `source` lacks of it are after its last
  record, and, when no month has a counterpart yet, every record of a page without `last`.
  Where `reference` is `source`, the same holds for the month compared with; a month that
  another `reference` lacks is a `fault`. A year of `year_line` when every month it lacks
  is still to come in `source`.
- A month of `net_transport` when the only days missing are after the last day of both
  sources, and its mean and season when that is so of every month they lack.
- A record of `free_convection` when the only days missing are after the source's last.
- `cdr.budget_closure` while the release starts at or after the last restart, if the
  run's output has no gap up to that restart.
- [`cdr.calcite_closure`](#calcite-in-the-budget) without a restart after the release's
  start, while the files show that the run has not got there.

These three cannot tell a young run from one that lost files: the sudden-step check,
`salinity.rise` and a month of `sst` judge the records they find, and nothing in those
says when the run began or that a file is gone. A `refresh:` glob that matches no file is
a `fault`, so give each segment a glob of its own.

An `sst` source with no model day that has observations gets no cause: that cannot tell
a gap in the observations from a wrong file.

An `inputs:` page's window that selects nothing is a `fault`: input files do not grow by
waiting.

These are `fault` although files were read: a `rivers:` file with no time records, a
`cdr.domega_*` check with no valid cell in any record, a `cdr.domega_*` or
`cdr.zero_test` check of a record in which a field is unusable in every wet cell, a
[`low_salinity`](#low-salinity) record with an unusable value or no wet cell (also one
whose `leave_out_km` leaves no cell to judge), a
budget or strait check whose output has a gap (see
[those checks](#budget-check-for-a-cdr-run)), and a
[limiter report](#the-positivity-limiters-report) of a log with no report at all, of a
tracer that no line names, or of one whose numbers cannot be read, and its
[shares](#as-shares-of-what-there-is) that are not known from the restarts or the log's
list of tracers.

When a suite's `refresh:` cannot take in all the files of a source or forcing entry, the
run adds a `refresh.files` record for it (`unevaluated`, `fault`), whichever pages read
it, also in a suite with no check page:

- a file that is empty, truncated, or not netCDF;
- a glob that matches no file, also when the entry's other globs match;
- for a `refresh.forcing` entry, also a build that fails, or a `ref` shared over
  different files.

In a chain, list only the files that exist by the time the check runs: a later segment's
folder is a glob that matches nothing.

The record names the globs, the files, or the error, and says so when the entry was not
refreshed and an older one of the same name may have been read. A file left out only for
being younger than the entry's `min_age` adds no record unless no file was left, and
neither does a run with `--no-refresh`.

Which level a finding gets is decided by the [limits](#limits), not by the code. (A few
detection details stay in the code: a sudden step must also change a series by 0.1%,
and a boundary-layer depth is bounded by the deepest water column around its cell,
plus 1%, since ROMS' KPP smooths it across neighboring cells.) The shipped
defaults give:

- **`stop`:** NaN or Inf in an ocean cell, in model output, an input file or the river forcing, and a [model log](#did-the-run-fail) with a line that reports a failure.
- **`info`:** an input field that is constant at every cell and step, and a field the model never computed (see `missing_value` below), and the smallest and largest values a suite's `extremes:` asks for, unless a limit judges them.
- **`report`:** everything else a check finds: values out of range in more than 0.1% of ocean cells, copies, all-zero fields, repeated restarts, sudden steps, rivers without a grid cell.

## In a suite

Every `health:`, `rivers:` and `inputs:` page adds its scan's records once, however many
of its figures the suite draws, and every `check:` page adds the records of a project's
own check ([Adding a check](#adding-a-check)). The [`extremes:`](run-health.md#smallest-and-largest-values)
of `health:` pages are added beside the scan's records: two per restart and variable, once for each scan however many of its pages name the variable. A run writes them to `checks.json` in the report folder:

```json
{
  "complete": true,
  "verdict": "report",
  "counts": {"pass": 212, "info": 1, "report": 3, "unevaluated": 0, "stop": 0},
  "limits": {"profile": "built-in", "file": null, "sha256": null},
  "modes": null,
  "checks": [{"id": "health.range", "source": "my_run", "quantity": "NO3", "...": "..."}]
}
```

The records are listed worst first. `modes` says whether the run was a test (`--smoke`,
`--only`), so a test-mode verdict is never taken for a real one. A run removes the previous
run's `checks.json` as it starts, and writes it again after each page that runs a check, so
a run that stops partway, even one killed outright (a batch job at its time limit), leaves
`"complete": false`, no verdict, and the records of its finished pages: a `stop` found
before the failure is kept. Each write replaces the whole file, so it is never read half
written. The run log ends
with the verdict and one line per record that is not `pass` or `info`.

From Python, {func}`~ocean_metrics.suites.run.run_suite` returns the same:

```python
from ocean_metrics.suites.run import run_suite

result = run_suite("mid-run-check.yaml")
result.verdict        # the worst level; None with no check page and nothing left out
result.checks         # the records
result.checks_file    # <report folder>/checks.json
result.exit_code      # whether the pages drew: not the verdict
```

A check page that fails, or whose source cannot be read, adds an `unevaluated` record
(`id` `health.page`, `inputs.page`, `rivers.page` or `check.page`). The exit code keeps its meaning: it
says whether the pages drew (see [Running a report](suites.md#running-a-report)), and
the verdict says what the checks found.

### Comparing two checks files

`ocean-metrics-checks compare` says whether two `checks.json` files hold the same records,
for instance after a change of code, or for a check run again:

```bash
ocean-metrics-checks compare old/checks.json new/checks.json
ocean-metrics-checks compare old/checks.json new/checks.json --rtol 1e-9 --all
# a side split over several runs
ocean-metrics-checks compare --a whole.json --b part-*.json
# the checks of a model's log, in two runs
ocean-metrics-checks compare one/checks.json two/checks.json --file-names
```

Records are matched by `id`, `when`, `where`, `source` and `quantity`. Where records of one
side share all five, those without a difference are matched first and the others in the
order of the file, and the output says so if such a pair was made. In a side of several
files, a record that is equal in every field to one of another of its files (one that each
part of a split run writes) counts once, and the output says how many.

The checks that read a model's log give its path as the `source`, and the folder is another
in every run, so none of their records would match. `--file-names` matches a source that is
a full path by the last part of it (`/runs/one/model.out` as `model.out`), and a list of
full paths by theirs, on both sides. The output says that it was used, and gives each file
name that more than one source of a side has: their folder does not tell those apart.

Two matched records are the same if

* their `level` and `cause` are equal;
* both or neither has a `value`, and two values are equal within `--rtol` (relative to the
  larger in size; below 1) or `--atol`. Both are 0 by default: exactly equal;
* their messages are equal: to the letter with both tolerances 0. With a tolerance, the
  decimal numbers of the messages (those with a point or an exponent, not inside a word)
  may differ by it, or by 1 part in 1000 of the larger, since a message rounds to about
  four digits. Everything else is still exact, whole numbers, dates, times and names
  included. A number that only a message tells can so differ by 1 in 1000 unseen when a
  tolerance is given, and `--atol` holds for every decimal number of a message, whatever its
  unit: a longitude too.

A `limit` that differs does not make records differ: it is said once for each limit name,
with the keys that differ. The `verdict` and `counts` of the files are not compared (the
verdict of each is in its head line), nor are `limits`, `modes` and `hooks`.

The output lists, in the order of `id` and then of `when` (never that of the file, which has
the worst level first), a head line for each file, the records on one side only and those
that differ (`--all`: every matched record), and ends in one line of counts with the worst
relative difference. That line also says how many of the same are `unevaluated` on both
sides.

| Exit code | Meaning |
|---|---|
| `0` | the same |
| `1` | something differs, or is on one side only |
| `2` | they could not be compared: a file that is missing, not JSON, not a checks file, without any record, or `"complete": false` (compared, and said so, with `--partial`); or wrong arguments |

From Python,
{func}`~ocean_metrics.checks_compare.compare_files` returns the same as a
{class}`~ocean_metrics.checks_compare.ChecksComparison`.

## Adding a check

A check of your own is a Python function that returns check records. A suite runs it
from a `check:` page and judges its records with everything else.

**1. Write the function** in a module of your project, for example
`halifax_checks/cfl.py`:

```python
from ocean_metrics.checks import CheckRecord


def hotspots(log: str, band: int = 10) -> list[CheckRecord]:
    """Count cells near an open boundary with CFL > 1 in many logged steps."""
    cells = count_boundary_hotspots(log, band)  # your own code
    return [
        CheckRecord(
            id="halifax.cfl_hotspots",
            source=log,
            quantity="cfl_hotspot_cells",
            value=len(cells),
            message=f"{len(cells)} cell(s) within {band} cells of an open boundary "
            "with CFL > 1 in at least 5 steps",
        )
    ]
```

Give each record the `id` of your check, what it read as `source`, and the number it
measured as `value`, and leave its level to the limits (step 2). Return one record per
thing measured, including the ones that will pass. A value that is NaN is never a pass:
the record becomes `unevaluated` (unless the function said `stop`, which stands). A
function may set `level=` itself; a limits entry for its `id` overrides that whenever the
record has a number, but never makes an `unevaluated` record anything else.

A function that needs more output than exists yet returns a record with
`level="unevaluated", cause="not_due"`, saying what it has and what it needs. One that
cannot read its file raises, and the page's record has the cause `fault`, whatever it
raises: what it had found by then is lost. So catch the
{class}`~ocean_metrics.checks.NotDueError` of an `om.health(time=...)` whose window the
run has not reached, and return a record for it.

**2. Add its limit** to your site's limits file, under `checks:` and the record's `id`:

```yaml
checks:
  halifax.cfl_hotspots:
    report: {above: 0}
    stop: {above: 5}
    basis: "D35: a CFL hotspot near an open boundary grows into a blow-up."
```

The entry's name must be the record's `id` exactly. A `checks:` rule judges the one
number with `below:` and `above:` (both strict: `above: 0` means more than 0); `where:`
and `share_pct:` are for `ranges:`. A record with no level and no limit is
`unevaluated`, so a check never passes by default.

**3. Make the module importable.** Install your project's checks into the environment,
or put the folder that holds `halifax_checks/` on `sys.path` (`PYTHONPATH`, or the
workflow that runs the suite). Each run imports a check run from a folder afresh, with
every module of its top-level package, so an edited check (or helper beside it) is the
one that runs; keep a project's checks in one package. A check installed into the
environment, or a package the program running the suite had imported itself, is
imported once per process. `checks.json` records each check's file and
its sha256.

**4. Add a page** to the suite, and point it at the limits file:

```yaml
limits: halifax-limits.yaml
defaults:
  logs: /runs/halifax/tasks/child-03/logs

pages:
  - title: "CFL hotspots near the open boundaries"
    check:
      call: "halifax_checks.cfl:hotspots"
      args: {log: "{logs}/roms.out", band: 10}
```

`call` names the function as `"package.module:function"`; it is imported, never
evaluated from text. `args` are its keyword arguments, and all the function is given:
anything it needs to know (a log, a folder, a source name, a threshold of its own) goes
there. They take `{placeholders}` from `defaults:` and `for_each` like any page: `"{logs}"`
alone keeps the default's own value (a list stays a list), and inside a longer string it
is filled in. Write a literal brace as `{{`.

The records are judged against the limits file, drawn as a table in the report, and go
into `checks.json` and the verdict with the same levels. A function that cannot be
imported, raises, or returns something that is not check records fails the page, and
the run records it as `unevaluated` (`check.page`); so does a function that returns no
records, or calls `sys.exit`. A single record that cannot be written as JSON (an object
in its `where`) is replaced by an `unevaluated` one, and the check's other records
stand.

To add a table or figures to the page, return a `CheckResult(records, table, figures)`
from `ocean_metrics.checks` in place of the list. `table` is a pandas `DataFrame`, written
as a CSV file under the report's `metrics/`. `figures` maps a file-name suffix to a function
that returns a matplotlib figure. It is called after the records are judged, so a figure
that fails to draw loses none of them.

Before a check judges a run, give it a test with a known answer: a log or a field where
you know what it must find.

## Release checks for a CDR run

For an alkalinity-release run, `ocean_metrics.release_checks` has three functions for
`check:` pages. Each reads a catalog source of the model's output record by record
(one record at a time; a plain `.nc` file opens as one chunk, so a read loads the
whole variable and peaks at about twice its size) and returns check records with a
number and no level, so the limits file decides the level.

```yaml
pages:
  - title: "Release source"
    check:
      call: "ocean_metrics.release_checks:release_source"
      args: {source: "run:cdr", forcing: "/runs/forcing/cdr_forcing.nc"}
  - title: "Aragonite saturation"
    check:
      call: "ocean_metrics.release_checks:delta_omega"
      args: {source: "run:cdr"}
  - title: "Zero test"
    check:
      call: "ocean_metrics.release_checks:zero_test"
      args: {source: "run:zero_test_avg"}
```

Only the quantities that must be exactly 0 have shipped limits (`stop` above 0):
`cdr.alt_source`, `cdr.source_while_off` and `cdr.zero_test`. Your site's limits file
supplies the rest: `cdr.source_rate`, `cdr.source_spread`, `cdr.depth_profile`,
`cdr.dic_source`, `cdr.domega_max` and `cdr.domega_second_max`. A record with a value
and no limit is `unevaluated` until it has one. All values are in the units
of the variables read; `where` is the lon/lat of the worst cell and `when` the record's
time.

- {func}`~ocean_metrics.release_checks.release_source` reads the `_cdr` daily averages
  (`ALK_source`, `DIC_source`, `ALK_ALT_source`, `DIC_ALT_source`, plus `sigma_w` and
  `Cs_w` and the grid). The nominal rate is the ALK row of the forcing's `cdr_trcflx`,
  summed over the release sources, as a step function (`cdr_time_interpolation =
  .true.` is not supported). The total is the sum of `ALK_source` over the wet cells.

  Inside a run segment ucla-roms applies a new forcing record one time step late: in
  each step it uses the last record whose time is strictly before the step's start. At
  a restart the first step uses the last record at or before the start. A record in a
  window's last step is first applied in the next window. Each output window
  `[start, end)` is one of three kinds, read from the forcing records it spans:

  - *Steady*: one rate throughout, as the model applies it. It is release-on when the
    rate is not 0 and release-off when it is. This needs no step length.
  - *Start change*: one rate throughout, but a different one before `start` (a forcing
    record at `start`). The window began at a restart, which applies the new rate all
    day, or inside a segment, which applies it for all but the first of its `N` steps.
    It is judged against whichever of the two rates is closer, unless the release turns
    off at `start`: the two cannot be told apart then, and the window is not judged.
    `N` is the window length over the step `dt` in seconds, from the `dt=` argument
    or else the source's `dt` attribute. GPU output (roms-marbl-gpu) writes no `dt`
    attribute, so pass it there. A `dt` that disagrees with the attribute raises, as does
    one that is not a positive number. Without a usable `dt` (none, or not dividing the
    window), a start-change window is not judged; neither is a window whose last step
    has a forcing record, since that record cannot be told from a change at the start
    of the next window.
  - *Transition*: the rate changes inside the window. It is not judged.

  A window that is not judged gets a `cdr.release_transition` record with no limit; its
  message says why. It is `unevaluated` when the rate changes and there is no usable
  `dt` to place the change, so a gate that stops on unevaluated records stops there.
  Otherwise it is `info`, and the message names what judges the windows around it:
  `cdr.source_spread` the steady release-on windows on either side of a rate change,
  `cdr.source_while_off` the release-off windows after a turn-off.
  `cdr.dic_source` and `cdr.alt_source` read every window.

  - `cdr.source_rate`: the largest `|total / nominal - 1|` over judged release-on
    windows (the closer of the two rates for a start-change window).
  - `cdr.source_spread`: `(max - min) / mean` of the totals of steady release-on
    windows only, since the rule is that the rate is constant. With none, it is an
    `info` record with no value.
  - `cdr.source_while_off`: the largest `|total|` over steady release-off windows, those
    whose forcing records are all 0.
  - `cdr.dic_source`: the largest `|DIC_source|` in any cell of any record.
  - `cdr.alt_source`: the largest `|ALK_ALT_source|` or `|DIC_ALT_source|` in a wet
    cell. A value that is not finite or is a fill (1e30 or more) in either field leaves
    it `unevaluated`, naming the field.
  - `cdr.depth_profile`: how far the release departs from uniform per unit volume. In
    each release column (total at least 1% of the largest column's) the source per
    unit thickness is compared with the column mean; the value is the largest
    `|c_k / mean - 1|` over columns and judged release-on windows. Thicknesses are those at a
    free surface of 0, which gives the same ratio for Vtransform 2. When a release-on
    window exists, a `Vtransform` other than 2 raises, which fails the whole page; a
    source that states none is read as 2, as everywhere else in ocean-metrics.

  With no release-on window, `cdr.source_rate`, `cdr.source_spread` and
  `cdr.depth_profile` are `info` records with no value; so is `cdr.source_while_off`
  with no release-off window.
- {func}`~ocean_metrics.release_checks.delta_omega` reads `CO3`, `CO3_ALT_CO2` and
  `co3_sat_arag` of the `_cdr` stream. A record's ΔΩ is `(CO3 - CO3_ALT_CO2) /
  co3_sat_arag` over the wet cells where `co3_sat_arag` is above 0 and both `CO3` values
  are finite and not a fill.
  - `cdr.domega_max`: the largest daily maximum.
  - `cdr.domega_second_max`: the second-largest daily maximum, so a limit on it reads
    "above X on more than one day" (an `info` record with no value for one record).

  A record with no valid cell leaves both `unevaluated`.
- {func}`~ocean_metrics.release_checks.zero_test` reads `ALK`, `ALK_ALT_CO2`, `FG_CO2`
  and `FG_ALT_CO2` from whichever stream holds them.
  - `cdr.zero_test`: the largest of `|ALK - ALK_ALT_CO2|` and `|FG_CO2 - FG_ALT_CO2|`
    over the wet cells of all records. A missing variable fails the page; a value that
    is not finite or is a fill makes the check `unevaluated`.

A site's limits file supplies the rest, for example:

```yaml
checks:
  cdr.source_rate:
    stop: {above: 1.0e-3}
    basis: "The release must deliver its nominal rate to 0.1%."
```

For a CDR-Lite run, whose releases are passive tracers in `_cdrtrc` files, see
[](cdr-lite.md).

## Budget check for a CDR run

`ocean_metrics.budget_checks:budget_closure` asks whether the alkalinity a run released
is all accounted for: at the last restart, the excess still in the domain plus what has
left through the open boundaries should equal the dose. Where the model buries calcite it
need not: see [calcite in the budget](#calcite-in-the-budget).

It reads three streams of the run and the forcing file: the `_rst` restarts (`ALK`,
`ALK_ALT_CO2`, `zeta`), the `_cdr` daily averages (`ALK_source`) and the `_uscl` hourly
boundary export (`ALK_add_east`, `_west`, `_north`, `_south`, those of the open
boundaries). Model output does not carry the grid, so build each stream's references
with the grid file (`make_kerchunk(..., grid=...)` or `build_kerchunk`, see
[kerchunk](kerchunk.md)); `add_source(..., grid=)` on the netCDF files does not attach
`sigma_w`, `Cs_w` or `hc`. Keep restarts with `keep="latest-per-file"`, and register
the files of **every month from the release start**.

```yaml
pages:
  - title: "Alkalinity budget"
    check:
      call: "ocean_metrics.budget_checks:budget_closure"
      args:
        restart: "run:rst"
        release: "run:cdr"
        export: "run:uscl"
        forcing: "/runs/forcing/cdr_forcing.nc"
```

The restart time `t` is that of its last record, and the release start `t_on` the first
forcing time with an ALK rate above 0. The inventory is `ALK - ALK_ALT_CO2` times layer
thickness and cell area over the wet cells inside the outer row of `rho` points, whose
inner face is where the model measures the export. Dose and export are sums over the
averaging windows from `t_on` on, each times its length; the last must end at `t`.

| id | value |
|----|-------|
| `cdr.budget_closure` | `\|(inventory + export) / dose - 1\|`, judged by the limits file |
| `cdr.budget_inventory` | mol, `info` |
| `cdr.budget_export` | mol, `info`; positive is out of the domain |
| `cdr.budget_dose` | mol, `info` |

No limit ships for the closure. Your site's limits file supplies it, for example:

```yaml
checks:
  cdr.budget_closure:
    stop: {above: 0.02}
    basis: "Released alkalinity must be accounted for to 2%."
```

The closure is `unevaluated`, and says why, when:

- the windows of the `_cdr` or `_uscl` records do not run unbroken from `t_on` to `t`,
  to within a second: a month is missing, the release or the restart falls inside a
  window, or the first forcing rate above 0 is earlier than the first window;
- those windows run past `t`: the last restart file is missing, or was cut short and
  left out of the references, or the run has written output since its last restart;
- the forcing never releases alkalinity, or starts at or after `t`;
- the dose is not above 0 although the forcing releases;
- a value is not finite or is a fill in a wet cell of a field, or anywhere along an
  exported side, land included.

Its [`cause`](#levels-and-the-verdict) is `fault` where a file may be missing or a record
was never written: the windows run past `t`, or leave out a time in which a whole window
would have ended; or a field has no usable value in a whole record. So a run that writes
output after its last restart fails a gated step. The cause is `not_due` when the release
starts at or after `t` and nothing else is wrong. The rest have none: also a run that goes
on from a restart inside a window. The model does not write the window it left, so the
budget of a release that began before the restart can never close. Write restarts where
the windows end.

The three amounts are still reported when they could be computed. A source that lacks a
variable, averaging windows or the grid fails the page, and so does a forcing file that
is missing, truncated or without records.

What it cannot see:

- **How long the windows are, from one window that ends with a month.** Whatever its length,
  it is taken for a calendar month's, so the next is expected to end with the month after.
  If the windows are really of a fixed length, those missing after it have no cause until
  then: 30-day windows from 1 April, 5-day ones from 27 January. With
  `stop_on_unevaluated: true` the step stops all the same.
- **Windows of 31 days** that begin with a month. They look like calendar months, so a
  restart inside the window that follows can be a `fault` with nothing missing. So can a
  restart after a change of the averaging length, such as from daily to monthly or back.
  Write restarts where the windows end.
- **Whether a run that starts after its release lost files.** That is a `fault`: give the
  check every segment since the release.
- **The short last window** that the boundary export writes where a run ends, if its file
  is missing: it has no cause.
- **A last month missing from all three streams.** The months before it close. The
  record's time (`when`) is the restart that was judged: see that it is the one you
  expect.
- **A month registered twice**, in references built with the default `keep="last"`: the
  later file's records replace the earlier ones. With `keep="all"` it is an overlap, and
  the check is `unevaluated`.
- **A wrong forcing file.** The dose is the model's own `ALK_source`, so a run that
  released the wrong amount still closes. `cdr.source_rate` compares the source with
  the forcing.
- **A small error in one month** shrinks against the growing dose in later months, so
  run the check every month.

(calcite-in-the-budget)=
## Calcite in the budget of a CDR run

With the omega option of its `caco3_bury_thres_opt`, MARBL buries calcite that reaches
the sea floor in water above a saturation, and dissolves it below (it has a fixed-depth
option too, which this section does not describe). A release changes the saturation, so
its run and its twin (`ALK_ALT_CO2`, `DIC_ALT_CO2`) bury different amounts, and
`ALK - ALK_ALT_CO2` is not conserved. Each mol of calcite takes **2 mol of alkalinity and
1 mol of DIC**: if that is all that the budget lacks, the DIC is short by half of what the
alkalinity is short by.

`ocean_metrics.efficiency_checks:calcite_closure` asks that of an explicit release (of
`ALK`, of `DIC`, or of both). Use it beside `cdr.budget_closure` wherever that one is off
by more than you expect: `cdr.budget_closure` alone cannot tell burial from a loss. It
reads the `_rst` restarts (`ALK`, `DIC`, their twins, `zeta`), the `FG_CO2` and
`FG_ALT_CO2` of the `_bgc_dia_avg` (or, with `stream: cdr`, `_cdr`) files, the `_uscl`
boundary export, the grid and the forcing, directly, not through a catalog:

```yaml
pages:
  - title: "Calcite in the budget"
    check:
      call: "ocean_metrics.efficiency_checks:calcite_closure"
      args:
        files: "/runs/output"
        grid: "/runs/grid.nc"
        forcing: "/runs/forcing/cdr_forcing.nc"
        time_step: 3600
```

At each restart after the release's start, in mol from the start to then, over the ocean
inside the outer row of `rho` points:

- `alk_short` = ALK added - (`ALK - ALK_ALT_CO2` in the domain) - (what left of it)
- `dic_short` = DIC added + uptake from the air - (`DIC - DIC_ALT_CO2` in the domain) -
  (what left of it)

| id | value |
|----|-------|
| `cdr.calcite_closure` | `\|dic_short - alk_short / 2\|` over the larger of `\|ALK added\|` and `\|DIC added\|`, judged by the limits file |
| `cdr.calcite_closure.alkalinity` | `alk_short`, mol, `info`; positive when the budget lacks it |
| `cdr.calcite_closure.carbon` | `dic_short`, mol, `info`; positive when the budget lacks it |

A value near 0 says that what calcite does not explain is small beside the amount
released. It does not say that the shortfalls are small, or that they are 2 to 1 where both
are small: the two `info` records say how large they are.

A limits entry `cdr.calcite_closure` judges the closure alone, `cdr.calcite_closure.*`
judges the two mol records and not the closure, and `cdr.*` judges all three, so that the
mol records are held against a number meant as a fraction.

No limit ships. Your site's limits file supplies them. Put a stop on the size of the
shortfall too, with `cdr.budget_closure`, for example (the numbers are made up):

```yaml
checks:
  cdr.calcite_closure:
    stop: {above: 0.0001}
    basis: "What the budget lacks must be calcite: 2 mol of alkalinity to 1 of DIC."
  cdr.budget_closure:
    report: {above: 0.02}
    stop: {above: 0.2}
    basis: "Burial changes this; a large miss is wrong whatever its ratio."
```

A restart is `unevaluated`, and says why, for the reasons of the
[inventory way](cdr-lite.md#by-inventory) of the explicit efficiency, and when the two
fluxes cannot be had up to it:

- the flux windows have a gap or an overlap between the release's start and the restart,
  or none ends at the restart;
- a flux is not finite or is a fill, or is 0 everywhere;
- `FG_CO2` and `FG_ALT_CO2` differ before the release, or are equal in every cell of a
  later window.

For a release at depth that has not reached the surface, `FG_CO2` and `FG_ALT_CO2` are
still equal, and DIC can equal its twin: this is a `fault`, "not in this run", although the
run is sound. The rule is the explicit efficiency's.

The `info` records that can still be had are given. Without any `_uscl` file what left is
not known, so no restart is judged. Flux or `_uscl` windows that run past the last restart add
an `unevaluated` record, `fault`: the last restart is missing, or the run has written output
since. Without a restart at or before the release's start the twins are taken to have been
equal, and the messages say so. Without a restart after the start there is one record,
`not_due` if the files show that the run has not got there.

What it cannot see:

- **A loss that is 2 to 1 for another reason**: water of the plume that is lost while its
  excess DIC to alkalinity is near 0.5, or a dose doubled in the forcing for a release of 2
  of alkalinity to 1 of DIC.
- **Alkalinity lost alone counts by half**: the value is in mol of DIC.
- **How large the shortfall is.** Only the two mol records and `cdr.budget_closure` say.

## Region checks

`ocean_metrics.region_checks` has seven functions for a run's behavior over a *region*, the
cells a [mask file](#mask-files) or a [region table](#region-tables) selects
([`salinity_beside`](#salinity-beside-a-reference-product) takes a table only). Each reads a
catalog source record by record: it opens the source with one record to a dask chunk (and
`sst`, one layer too), so a record's read fetches that record only, also from a classic or
CDF5 netCDF file. This holds when the source's own storage chunks are one record each, or it
is not chunked; a store whose chunks hold several records is read a stored chunk at a time.
A read plans little beyond the chunks it asks for, so a check's time grows about in proportion to
the length of its period. A small cost that grows with the number of chunks is left: about
20 ms a read at 73,000 chunks, and about twice that for as many chunks in a netCDF file a
record. Where a check reads one level of files whose levels
lie in one uncompressed block, give the [`refresh:`](suites.md#refresh-cataloging-the-model-files)
source `subchunk: {s_rho: 1}`: each read then fetches that level alone, not the whole block.
A file whose block holds several records needs its time dimension named too
(`{ocean_time: 1, s_rho: 1}`, with the files' own name for that dimension).
`sst` reads only the top layer of `temp` on days the observations have data in the region
(with `window_means`, of matched windows), and each month's observations once, as one
block over the region's bounding box.
[`surface_monthly`](#a-surface-field-against-a-monthly-product) holds one day of one field
at a time (with `vapor_window_means`, it keeps one record's surface `temp` and `salt` for the
days of its window).
[`salt_restoring`](#fresh-water-from-the-salinity-restoring) reads one record of the top
layer at a time, and of its target the region's cells only.
[`monthly_difference`](#one-month-beside-another) reads one record of the top layer at a time,
each once, and keeps only each month's sums at the region's cells. What the
checks judge has a number and no level, so the limits file decides the level. No limits ship
for them: your site's limits file supplies the numbers for `salinity.level`,
`salinity.rise`, `salinity.drift_year`, `salinity.change_beside_sum`,
`salinity.min_surface`, `salinity.min`, `sst.bias`, `sst.rmse`, `sst.error_two_months`,
`surface_monthly.bias`, `salt_restoring.month`, `salt_restoring.year`,
`monthly_difference.mean.<name>` and `monthly_difference.within.<name>`. A
record with a value and no limit is `unevaluated`, which outranks a `report` in the run's
verdict, so give a limit to every such id a page returns ([one `.*` entry](#limits) can
serve many ids). The exception is `sst.rmse` and `sst.error_two_months` of a page with
[`window_means`](#what-the-checks-report), which are `info` without a limit.

```yaml
pages:
  - title: "Salinity of the region"
    check:
      call: "ocean_metrics.region_checks:salinity"
      args: {source: "run:child", region_mask: "/data/region.nc"}
  - title: "Salinity beside the reanalysis"
    check:
      call: "ocean_metrics.region_checks:salinity_beside"
      args:
        source: "run:child"
        reference: "site:reanalysis_daily"
        region_mask: "/data/regions.yaml"
        mask_variable: "bay_a"
  - title: "Lowest salinity near the river"
    check:
      call: "ocean_metrics.region_checks:salinity_minimum"
      args: {source: "run:child", region_mask: "/data/river-mouth.nc"}
  - title: "SST against OISST"
    check:
      call: "ocean_metrics.region_checks:sst"
      args:
        source: "run:child"
        obs: "coastwatch:ncdcOisst21Agg"
        region_mask: "/data/region.nc"
        min_days: 28
```

### Salinity beside a reference product

A region's mean salinity changes within a month by season and currents, so its change alone
says nothing about a drift of the model. `salinity_beside` sets it beside the same change in
a gridded daily product, such as the reanalysis the model started from.

- `source` holds daily averages; a record's day is as for `sst`, so one stamped 00:00 is of
  the day before. A day of the reference is the date of its time stamp. `reference` is a catalog
  source with `sea_water_salinity` on depth and a regular 1-D longitude and latitude, whose
  entry states the axes `T`, `X`, `Y` and `Z`. `region_mask` is a region table: a mask file
  is on the model's grid alone, and raises.
- The model's mean is that of `salinity`. The reference's is over its cells whose center is
  in the region and inside the outline of the model's grid (the ring of its outermost rho
  points), weighted by layer thickness times the cosine of latitude. The layer edges are 0,
  the middles between the depths, and one as far below the last depth as the edge above it
  is above. The cells are those with a value on the first day read.
- A month's change runs from the last day of the month before (in the first month, from
  the source's first day) to the month's last day. A source that starts on the last day of
  a month has its first month after it.
- Only those days are read, one at a time, and of the reference only the box around the
  region (a region across the product's longitude seam reads its full width). This holds for
  a reference of one file or one kerchunk reference
  ({func}`~ocean_metrics.build.make_kerchunk`). From an entry that lists several files,
  whole days or whole files are read, which can take all the memory: make one reference
  of them.
- The sum starts at the source's first day, whichever that is; its message names the day.

For each month (`when` is `2020-03`), with ids ending in the region's name:

- `salinity.change.<name>`: the model's change (`info`).
- `salinity.reference_change.<name>`: the reference's (`info`).
- `salinity.change_beside.<name>`: model minus reference (`info`).
- `salinity.change_beside_sum.<name>`: model minus reference from the first day to the
  month's end. **This is the one your limits judge**; its message gives both means on both
  days and the number of cells of both.

```yaml
checks:
  salinity.change_beside_sum.*:
    report: {below: -0.3, above: 0.3}
    basis: "made up"
```

A record is `unevaluated` when a day it needs cannot be had. The cause is `not_due` for a
month the source ends within. It is `fault` for a month's last day that the source lacks
though it has later ones, for a day the reference lacks, for a day on which the reference
has values in other cells than on the first day read, and for a region without a cell in
the reference (the model's change is still given). A day the source lacks takes away the
records that need it; the sum of a later month needs only the first day and its own last
one, so it goes on.

### A surface field against a monthly product

`surface_monthly` sets a surface field of a run, such as pCO2, beside a gridded monthly
product, by region and calendar month.

```yaml
  - title: "Surface pCO2 against OceanSODA"
    check:
      call: "ocean_metrics.region_checks:surface_monthly"
      args:
        source: "run:surface_daily"
        obs: "oceansoda"
        quantity: "surface_partial_pressure_of_carbon_dioxide_in_sea_water"
        region_mask: "/data/regions.yaml"
        mask_variable: "bay_a"
        vapor_source: "run:daily"   # temp and salt, for a source in ppmv
```

and in `limits.yaml`, for the model minus the product (made-up numbers):

```yaml
checks:
  surface_monthly.bias.*:
    report: {below: -100, above: 100}
    basis: "made up"
```

- `source` holds daily means on the model's grid (of a field with levels, the top one is
  read). A record's day is as for `sst`. `quantity` is a standard name or
  vocabulary key that both sides have. Name a model variable that
  the package does not know in its catalog entry: MARBL's `pCO2SURF` with
  `standard_names={"pCO2SURF": "surface_partial_pressure_of_carbon_dioxide_in_sea_water"}`
  to `add_source`, or in a suite with `standard_names:` on the
  [`refresh:` source](suites.md#refresh-cataloging-the-model-files).
- A 2-D surface stream, such as `_bgc_dia_avg`, carries no grid: build its references with
  the grid file (`make_kerchunk(..., grid=...)`, see [kerchunk](kerchunk.md)) and give
  those to `add_source`; a suite's `refresh:` source does both with `grid:`. The check needs `mask_rho`, `lon_rho` and `lat_rho` from it, and
  the reader `h`, `sigma_r`, `Cs_r` and `hc`.
- A month's mean is the mean of its daily means, and needs every day of the month, once.
  The product's record is the one stamped in that month and year, never a climatology.
- The region's wet cells are averaged within each product cell, and product cells without a
  value are left out of both sides. The regional mean is weighted by the cosine of the
  latitude of the product cell. `min_cells` (default 1) is the fewest cells with a value
  that a month is judged on.
- **A mole fraction is not a partial pressure.** MARBL writes `pCO2SURF` in `ppmv`, the
  product is in `uatm`. The check converts with `pCO2 = xCO2 x (1 - pH2O)` at 1 atm, `pH2O`
  of Weiss and Price (1980) from the surface `temp` and `salt` of `vapor_source` on the same
  day (or of the window that holds the day, below), and says so in its messages. Without
  `vapor_source` it raises.
- With `vapor_window_means: true` the records of `vapor_source` are means over whole days,
  those of their averaging windows, such as `temp` and `salt` averaged over 5 days beside a
  daily surface field. A day of `source` takes the record whose window holds it, for the
  water vapor pressure and the density alike; the product, the field and the month are as
  without it. The windows follow the rules of `window_means` of
  [`sst`](#what-the-checks-report): a source without them raises, and so does a window that
  does not start and end at 00:00, has no length, is out of order or overlaps the one
  before it. A day
  that no window holds is one that `vapor_source` lacks, a `fault`, also the newest days of
  a run whose window is not yet written. The messages say that `temp` and `salt` are means
  over several days. Where `vapor_source` is not read, the option has no effect.

The records, each id ending in the region's name with a table:

- `surface_monthly.bias`: model minus product, one for each month, for the limits file.
- `surface_monthly.change` (`info`): the model's mean of the month minus that of the run's
  first day. It is taken over all the region's product cells, with or without a value, so
  that both ends use the same cells.
- `surface_monthly.product` (`info`): the product's catalog entry, file name and version.

A month is `unevaluated` when a day is missing or there twice: `not_due` while the source
ends in it and can still complete it, else `fault`. A day that `vapor_source` lacks is a
`fault`. So is, for the bias, a month that the product lacks or in which it has too few
cells. Without the first day there is no change.

With `name: pco2`, the ids are `surface_monthly.bias.pco2` (then the region's name), so two
quantities or two products in one suite can have limits of their own.

Between an amount per volume and one per mass (`talk`, `dic`) the conversion uses the
model's own surface density of the day (TEOS-10; with `vapor_window_means`, from the means
of the window that holds it) if `vapor_source` is given, else
1025 kg/m3, and the message says which. A salinity below 0 counts there as fresh water.

**What the check cannot see:**

- whether a record is the mean of its day or an instant: nothing reads the averaging window
  (but that of `vapor_source` with `vapor_window_means`);
- a product whose time stamp falls in another month than the mean it holds;
- a climatology stamped in the run's year;
- a `vapor_source` of another run on the same grid and days.

### Fresh water from the salinity restoring

A run that restores its surface salinity toward a target adds the salt flux
`-rate * (S - target)` to its top layer, and writes neither the flux nor the target it used.
`salt_restoring` computes the flux from the run's mean salinity and the forcing files, by
region, month and year. Where it is large, a steady salinity says nothing about the run's
own rain, rivers and exchange.

```yaml
  - title: "Fresh water from the salinity restoring"
    check:
      call: "ocean_metrics.region_checks:salt_restoring"
      args:
        source: "run:daily"
        target: "/data/forcing/surface_*.nc"   # sss on sss_time
        rate: 0.1                              # cm/day, the namelist's dSSSdt
        region_mask: "/data/regions.yaml"
        mask_variable: "bay_a"
```

and in `limits.yaml`, in m/yr, on both sides of 0 (made-up numbers):

```yaml
checks:
  salt_restoring.*:
    report: {below: -0.5, above: 0.5}
    basis: "made up"
```

The records of `source` are one a day. A run that writes means over several days needs
[`window_means`](#restoring-from-window-means).

The records, each id ending in the region's name with a table:

- `salt_restoring.month`: one for each calendar month from the source's first day to its
  last, `when` `2020-03`.
- `salt_restoring.year`: one for each calendar year of those days, over all days of the year.

The value is a flux of fresh water in m/yr, **positive where the restoring adds fresh water**
(the run is saltier than its target):

```text
flux = rate/100 * 365.25 * mean(S - target) / mean(S)
```

`S` is the mean of the top layer over a day, or over a window, the target is linear in time
between its records and taken at 12:00 of the day, and each mean is over the region's wet
cells, weighted by cell area, and over the days of the period. Both means are taken before
the division, so a cell beside a river, where `S` is near 0, does not run away. The message
gives the two mean salinities, the days, and what the flux averages **cell by cell, without
the sign**: the same with `mean(|mean over days of (S - target)|)` on top, since a region
can add in one place what it removes in another.

- `source` holds daily means of `salt` on a grid with `pm` and `pn`. A record's day is as for
  `sst`. With `window_means` it holds [means over several days](#restoring-from-window-means).
- `target` is a path, a glob or a list of them: the forcing files with `sss` on `sss_time`,
  read as one series. Matched files without `sss` are passed over, and a glob or path that
  matches nothing raises. `sss_time` is read as the model reads it, in days from the run's
  reference date (that of `source`): a file in another unit raises, and so does one that
  states another date or hour to count from (in the attributes of `sss_time`, else in
  `model_reference_date`), or one that cannot be read. A `source` that states no reference
  date raises too. Two records of one time are compared only if a day needs them: they count
  once if they are the same in the region, and raise if not.
- The message says from how many records of the target the period was made, and the longest
  time between two of them.
- A period is `unevaluated` when a day of it is missing or there twice (`not_due` while the
  source ends in it and can still complete it, else `fault`), when its days are not all
  between the target's first and last record (`fault`, saying what the target covers), and
  when the region's mean salinity is not above 0 (`fault`).
- A target that is a climatology raises: the check takes records of given dates. So does a
  target on another grid, and `salt` or `sss` that is not finite in the region.

**What the check cannot see:** whether `rate` and `target` are those the run used, whether a
record of `source` is the mean of its day or window, and how much the salinity within a day
departs from its mean where the target changes fast. A missing file of the target between
two others is bridged by a line without a word, as the model would: the message says how far
apart the records were, and the check does not judge it.

#### Restoring from window means

Add `window_means: true` for a run whose salinity is written as means over whole days, such
as 5 days, in place of daily means:

```yaml
  - title: "Fresh water from the salinity restoring"
    check:
      call: "ocean_metrics.region_checks:salt_restoring"
      args:
        source: "run:five_day"
        window_means: true
        target: "/data/forcing/surface_*.nc"
        rate: 0.1
        region_mask: "/data/regions.yaml"
        mask_variable: "bay_a"
```

Each record is then a mean over the whole days of its averaging window (`avg_begin_time` to
`avg_end_time`), and windows of different lengths may follow one another. A source without
windows raises, and so does a window that does not start and end at 00:00, has no length, is
out of order or overlaps the one before it. A record's salinity counts once for each day of
its window, and the target is taken at 12:00 of each of those days, so a year gives the same
number as from daily means. The message also counts the windows, and gives a month's first
and last day where they are not those of the calendar month.

- **A month** is the windows whose middle lies in it (a middle at 00:00 of the first belongs
  to the later month), whole: its days may reach into the months beside it. It is
  `unevaluated` when a day of the calendar month is in no window, when no window has its
  middle in it, and when the target does not cover the days of its windows.
- **A year** is the windows that lie in it, all of them, also when a month of it has no
  window of its own. It is `unevaluated` when a day of it is in no window, when a window
  lies over its beginning or end (a window over New Year leaves both years unevaluated), and
  when the target does not cover it. The message names such a window if nothing is at fault.
- The cause is `fault` for a target that does not cover, or a day in no window that is not
  after the source's last day. Else it is `not_due` when the days in no window all come after
  that day, except for a year with a window over its beginning. That year, a year with a
  window over its end, and a month with every day in a window and no window's middle have no
  cause, if nothing is at fault.

### One month beside another

`monthly_difference` compares the top level of a field with that of another month or another
run, by calendar month and region. It answers two questions, with one page each.

**Has the run stopped drifting?** This January minus last January, the run beside itself:

```yaml
  - title: "Surface DIC, this year minus last"
    check:
      call: "ocean_metrics.region_checks:monthly_difference"
      args:
        source: "run:daily"
        reference: "run:daily"
        variable: "DIC"
        years_later: 1
        name: "dic_year"
        salt_source: "run:daily"       # optional: at salinity 35
        year_line: 4                   # optional: the year's mean, months beyond it
        region_mask: "/data/regions.yaml"
        mask_variable: "bay_a"
```

**Do two runs differ that should not?** Run A minus run B, the same days, here with another
name for the field in A:

```yaml
  - title: "Surface DIC, run A minus run B"
    check:
      call: "ocean_metrics.region_checks:monthly_difference"
      args:
        source: "run_a:daily"
        reference: "run_b:daily"
        variable: "DIC_ALT_CO2"
        reference_variable: "DIC"
        name: "dic_runs"
        within: 0.25                   # mmol/m3
        region_mask: "/data/regions.yaml"
        mask_variable: "bay_a"
```

and in `limits.yaml` (made-up numbers):

```yaml
checks:
  monthly_difference.mean.dic_runs.*:
    report: {below: -0.1, above: 0.1}
    basis: "made up"
  monthly_difference.within.dic_runs.*:
    report: {below: 90}
    basis: "made up"
  monthly_difference.mean.dic_year.*:
    report: {below: -5, above: 5}
    basis: "made up"
  monthly_difference.year.dic_year.*:
    report: {below: -4, above: 4}
    basis: "made up"
  monthly_difference.months_above.dic_year.*:
    report: {above: 6}
    basis: "made up"
  monthly_difference.months_below.dic_year.*:
    report: {above: 6}
    basis: "made up"
```

The records, each id ending in the region's name with a table:

| Id | `when` | Value |
|---|---|---|
| `monthly_difference.mean.<name>` | each month of `source` | the area-weighted mean over the region's wet cells in `source` minus that in `reference`; with `relative: true`, `100 x (source - reference) / \|reference\|` of those means, in per cent |
| `monthly_difference.within.<name>` | each month, with `within` | per cent of the region's cells (counted, not weighted by area) whose own month difference is at most `within` in size |
| `monthly_difference.year.<name>` | each year of `source`, with `year_line` | the plain mean of the year's twelve monthly differences: each month counts the same |
| `monthly_difference.months_above.<name>` | each year, with `year_line` | how many of the twelve are above `year_line` |
| `monthly_difference.months_below.<name>` | each year, with `year_line` | how many are below minus `year_line` |
| `monthly_difference.largest.<name>` | the month of the value | `info`: the mean difference largest in size over the months, with its sign; `unevaluated` if a month could not be had, saying how many and why the first of them was not |

- **The year** (`year_line`, in the unit of the difference: per cent with `relative`): for
  each calendar year of `source` of which a month is asked for (all those of `source` with
  a counterpart, or `first` to `last`). "Above" and "below"
  are strict, as a limit's are. The three records have no level of their own, so give each a
  limit (a month count needs one too, or its record is `unevaluated`). **A year needs all
  twelve months:** if one could not be had, or was not compared, the three records are
  `unevaluated`, saying how many months lack and naming the first. They are `fault` if a
  lacking month is one, `not_due` only if every lacking month is still to come, and else
  have no cause. So has a month left out by `first` or `last`, one before `source` begins
  and one whose counterpart is before `reference` begins: nothing is broken, and no later
  output brings it in. For the year, a month still to come in `source` is `not_due`,
  whatever `reference` lacks. A year of which no month is asked for, such as
  the first year of a run beside itself, gives no record. The year records come after those
  of the months and before `largest`.
- **A record is a mean over whole days**: those of its averaging window
  (`avg_begin_time` to `avg_end_time`, as for [`window_means`](#what-the-checks-report)) if
  the source has them, else its one day as for `sst`. **A month is the records whose middle
  lies in it** (a middle at 00:00 of the first belongs to the later month), weighted by their
  days, and needs a record for every one of its calendar days.
- A record at an instant (`avg_begin_time` equal to `avg_end_time`), such as begins and ends
  a segment's sensitivity file, has no days and is passed over; the messages of `mean` and
  `within` of the months had say how many were.
- With `years_later: 0` the two months must be made of windows of the same days (a `fault`
  otherwise, naming the first that differs), so the difference is the mean of the
  differences window by window. Years apart need not match: 29 February is simply one more
  day of its month.
- The months are all those of `source`, or `first` to `last` (`"2012-03"`). A month whose
  counterpart is before `reference` begins is left out. With none left, every id of
  `mean`, `within` and `largest` is `unevaluated`. `largest` names every month that was not compared because one source does
  not reach it: those left out, and with `years_later: 0` the months of `reference` that
  `source` does not hold.
- `source` and `reference` are on one grid, and the two fields in the same units.
- **At salinity 35** (`salt_source`): `35 x` the region's month mean of the field `/` the
  region's month mean of surface `salt`, over the very days of the field's records. The
  salinity may be daily, or in windows that together fill those days. The two means are
  divided, not the cells, so a cell beside a river does not run away. Another `reference`
  source needs `reference_salt_source`.
- `skip_zero: true` is for a field where exactly 0 means "no value": a cell with a 0 in any
  record of either month is left out of both, and the message says how many. A difference
  can then rest on few of the region's cells, which a limits file cannot see.
- A month is `not_due` when the only days `source` lacks of it are after its last record,
  or those `reference` lacks where it is `source`. It is a `fault` for another day missing or
  a day there twice, for a month another `reference` lacks, for salinity
  that does not fill the days or whose mean is not above 0, for a region whose cells are all
  left out, and for `relative` against a mean of 0.

**What the number does not say:** a difference of two years holds the weather of the two years
as well as drift, so one year's difference is no trend. A regional mean hides differences
that cancel within the region; `within` shows how many cells differ, not by how much or in
which direction. The check cannot tell a mean over a day from an instant where a source has
no averaging windows.

**Windows that are not cut at the turn of a month** give two months that cover days a little
apart in the season, and a seasonal cycle then reads as a small difference. The message of
`mean` gives the first and last day that each month's records cover. A day by which the two
months' days lie apart in the season is worth at most `2 pi / 365`, 1.7 %, of the amplitude
of a yearly cycle.

### Mask files

The region is a 0/1 variable of a netCDF file (`mask_variable`, default `mask`) on the
source's rho grid. A mask of another shape, one with values other than 0 and 1 or one
that selects no wet cell raises, naming both shapes; cells it selects that are land are
ignored. If the mask file has 2-D `lon_rho`/`lat_rho` (or `lon`/`lat`,
`longitude`/`latitude`), they are compared with the source's grid, to 0.001 degrees
(longitudes modulo 360), and a mismatch raises, naming the largest difference: a mask
flipped or transposed against the grid is caught. A mask without coordinates is taken in
the source's (y, x) order, as stored, and nothing can tell it from a flipped one.

### Region tables

A region table is a YAML file of outlines: easier than a mask to write, to read and to
check, and it fits any grid. Give its path as `region_mask` (the ending, `.yaml` or
`.yml`, is what tells it from a mask) and a region's name as `mask_variable`.

```yaml
source: "where the outlines are from"
exclude:                       # optional: cells in one of these are in no region
  - {lon: [140, 142]}
regions:
  - name: bay_a
    polygon: [[150, -40], [154, -40], [152, -36]]   # longitude, latitude
  - name: bay_a_west
    polygon: [[150, -40], [154, -40], [152, -36]]
    lon: [150, 152]            # with a polygon: a cell must be in both
  - name: box_b
    lon: [150, 160]
    lat: [-44, -38]
    without: [bay_a]           # less the cells of these regions, which stand above it
  - name: rest                 # no shape: every wet cell of the grid
    without: [bay_a, box_b]
```

- A cell belongs to a shape by its center, on the grid's 2-D longitude and latitude. Only
  wet cells are ever in a region.
- A polygon closes by itself. Its sides are straight in degrees, the even-odd rule says
  what is inside, and it is half-open: a cell center on a side that two polygons share
  is in exactly one of them, if both give the side with the same two corners. No side may
  be more than 180 degrees of longitude long: give such a side a corner between.
- `lon` and `lat` hold from the first number up to, not including, the second.
- Longitudes are compared modulo 360, so a table in -180 to 180 fits a grid in 0 to 360
  and the other way around. Write a shape across the date line with increasing numbers
  (`[170, 190]`).
- Regions may overlap. `without` takes the cells of regions above it away.

A table that is not right raises, naming the region: an unknown key, a key without a
value, a polygon of fewer than three corners, a longitude below -360 or above 720, a latitude beyond 90, a range that does not increase, a shape 360
degrees wide or more, a name given twice or with anything but letters, digits, `_` and
`-`, a `without` of a name that does not stand above, an `exclude` entry without a shape.
So do a `mask_variable` that is no region of the table and a region without a wet cell.

**With a table every record's id ends in the region's name** (`salinity.rise.bay_a`,
`sst.bias.bay_a`), so each region can have its own limit. One page for each region:

```yaml
limits: limits.yaml
pages:
  - title: "Salinity of {region}"
    for_each: {region: [bay_a, box_b]}
    check:
      call: "ocean_metrics.region_checks:salinity"
      args: {source: "run:child", region_mask: "/data/regions.yaml", mask_variable: "{region}"}
```

and in `limits.yaml`, a default for all regions and an exception for one (made-up
numbers):

```yaml
checks:
  salinity.level.*:
    report: {below: 33, above: 37}
    basis: "made up"
  salinity.rise.*:
    report: {above: 0.5}
    basis: "made up"
  salinity.rise.bay_a:          # a river enters here
    report: {below: -2, above: 2}
    basis: "made up: an exception"
  salinity.drift_year.*:
    report: {above: 0.5}
    basis: "made up"
```

An exception takes the default's place whole: a `stop` or `report` that it leaves out is
not taken from the default. `salinity.min.*` does not judge `salinity.min_surface.<name>`,
which needs its own entry.

### A table on a grid

Look at a table before you use it.
{func}`~ocean_metrics.regions.region_sizes` takes a ROMS grid file (`lon_rho`,
`lat_rho`, `mask_rho`, `pm`, `pn`, `h`) and the table:

```yaml
pages:
  - title: "Regions"
    check:
      call: "ocean_metrics.regions:region_sizes"
      args: {grid: "/data/grid.nc", regions: "/data/regions.yaml"}
```

The page has a map of the regions, a table with each region's cells, area, mean depth,
range of longitude and latitude and overlaps, and these records, `info` unless your
limits judge them:

- `regions.cells.<name>`: the number of wet cells; `unevaluated` for a region with none.
- `regions.overlap`: the number of wet cells in more than one region, with each pair's
  count.
- `regions.none`: the number of wet cells in no region, with their share.

A grid file that is missing or cannot be read fails the page.

### What the checks report


- {func}`~ocean_metrics.region_checks.salinity` reads `salt`, `zeta`, `pm`, `pn`, `h` and
  the grid with `sigma_w` and `Cs_w` (Vtransform 2 only; another raises). A record's
  mean is volume-weighted: layer thickness from the record's own `zeta`, times the cell
  area (the source's `cell_area`, `1 / (pm * pn)`). A `salt` that is not finite or is a fill in the region raises.
  - `salinity.level`: the mean of the last record.
  - `salinity.rise`: the last record's mean minus the mean of the earliest record no more
    than 32 days before it, so a source longer than a month gives the rise of its last
    month. If that record is less than 27 days before the last, the record is
    `unevaluated`, saying the span, with the cause `not_due` when the whole source spans
    less than 27 days.
  - `salinity.drift_year`: the largest `|mean(t2) - mean(t1)|` over record pairs 360 to
    370 days apart; `when` is the worst pair. With no such pair (a monthly source never
    has one) it is an `info` record with no value.
- {func}`~ocean_metrics.region_checks.salinity_beside` reads of the model what `salinity`
  does, and raises where it does. Its records are described
  [above](#salinity-beside-a-reference-product).
- {func}`~ocean_metrics.region_checks.salinity_minimum` reads `salt` in every record of the
  source, for a small region around a river's sources. A `salt` that is not finite or is
  a fill in the region raises.
  - `salinity.min_surface`: the lowest salinity of the top layer.
  - `salinity.min`: the lowest of all layers.
  - `where` and `when` are the cell and the record of the value. The message adds the row
    and column, counted from 0, and for `salinity.min` the layer, counted from 1 at the
    bottom.
  - Set the limit for the kind of output the page reads: the lowest daily mean of a month
    is not the lowest value in the month's last restart. Every record of the source counts,
    so a source that spans several months keeps reporting an early low value.
- {func}`~ocean_metrics.region_checks.surface_monthly` compares a surface field with a
  monthly product; its records are described
  [above](#a-surface-field-against-a-monthly-product).
- {func}`~ocean_metrics.region_checks.salt_restoring` gives the fresh water that the
  salinity restoring puts in; see [above](#fresh-water-from-the-salinity-restoring).
- {func}`~ocean_metrics.region_checks.monthly_difference` sets a month of one surface field
  beside a month of another; see [above](#one-month-beside-another).
- {func}`~ocean_metrics.region_checks.sst` compares the model's top-layer `temp` with a
  gridded daily SST source, `obs`, with a regular 1-D longitude and latitude: the shipped
  `ncdcOisst21Agg`, or a local file that your own catalog registers
  (`build.add_source`; its variable must be `sea_surface_temperature`, a size-1 `zlev`
  is dropped). The obs must declare their missing data (`_FillValue` or
  `missing_value`): an undeclared fill is read as data (only values of 1e30 or more are
  dropped on their own). Longitudes in 0 to 360 and -180 to 180 are both handled; a region cell
  outside the obs grid raises, and so does a model SST that is not finite in the region.
  The model's records must be daily averages: a record's day is its time minus 12 hours
  plus 1 second, floored to the day, so an average stamped at its center or its end
  lands on its own day (two records on one day raise), but an instantaneous record at
  00:00 falls on the day before. A day counts only if the observations have data in the
  region on it; the days of `min_days` and of the message are those. For each such day,
  the region's wet cells are
  binned into the obs cells holding them and averaged per obs cell (cells unweighted);
  obs cells with no datum that day are skipped. Per calendar month, model and obs are
  averaged per obs cell over the matched days, then:
  - `sst.bias`: the mean over obs cells of model minus obs.
  - `sst.rmse`: the root of the mean over obs cells of that difference squared.
  - Both have `when` set to the month (`2012-03`), and are `unevaluated` for a month
    with fewer than `min_days` matched days (default 28), saying the count (for when
    that is `not_due`, see [the causes](#levels-and-the-verdict)). With no
    matched day in the whole source there is one `unevaluated` record of each.
  - `sst.error_two_months`: for each pair of consecutive evaluated months, the smaller
    of the two months' `max(|bias|, rmse)`. With no such pair, an `info` record with no
    value.

  With `window_means: true` the model's records are means over whole days, those of
  their averaging windows (`avg_begin_time` to `avg_end_time`), such as means over 5
  days. Windows of different lengths may follow one another, and daily averages with
  windows are read too. A source without windows raises, and so does a window that does
  not start and end at 00:00, has no length, is out of order (starts before the one before
  it) or overlaps the one before it: the page could not evaluate. The records then differ from those above in this:
  - The observations are averaged over the days of each window, each day weighing the
    same. An obs cell counts in a window only if it has a value on every one of its
    days. A window is matched only if the observations have a record of each of its
    days and at least one of the region's cells counts.
  - A month is the windows whose middle lies in it, weighted by their days; a middle at
    00:00 of the first of a month belongs to the later month. The windows are whole:
    days of one that lie in the neighboring month stay with it. Per obs cell the sums
    run over windows times days.
  - A month is `unevaluated` when a day of it lies in no window of the source, or a
    window of the month is not matched; the message says how many days of the month have
    no window and how many of its windows are not matched, with the first of each. So is
    a month that no window of the source has its middle in, though windows of other months
    cover its days. `min_days` is not used. Every month from that of the first window to that of
    the last is reported. With no matched window in the whole source there is one
    `unevaluated` record of each.
  - `sst.bias` is judged as above. `sst.rmse` and `sst.error_two_months` inform, at
    level `info` with their value: a mean over days varies less than a day does, and
    limits for daily values do not apply to it. **Give these two ids no limit on such a
    page**: an entry that matches them (also `sst.*`) judges them all the same, as for
    any record.

## Mixed layer against a climatology

`ocean_metrics.mixed_layer_checks.mixed_layer` sets a run's mixed layer beside a monthly
climatology, by region and month. It reads daily averages of `temp`, `salt` and `zeta` on
model levels, one day at a time, and finds the mixed layer of each column from that day's
profiles: the depth where potential density exceeds its value at 10 m by 0.03 kg/m3
(`threshold` and `ref_depth` change both numbers; a salinity below 0 counts as fresh water). It then averages the days, never the
profiles of a month, on the product's cells, weighted by the cosine of latitude. Depths,
`ref_depth` and the mixed layer alike, are measured from the sea surface (the record's
`zeta`), as in a profile.

```yaml
pages:
  - title: "Mixed layer"
    check:
      call: "ocean_metrics.mixed_layer_checks:mixed_layer"
      args:
        source: "run:child"
        obs: "site:mld_climatology"
        region_mask: "/data/regions.yaml"
        mask_variable: ["bay_a", "bay_b"]  # read the run once for both
        obs_variable: "mld_raw"            # judged
        obs_beside: "mld"                  # reported only
        reanalysis: "site:reanalysis_daily"
        min_cells: 3
        max_mixed_to_bottom: 0.1           # the default
```

It returns, for each region, one `info` record that names the product and the criterion
(`mixed_layer.product.<region>`), and for each month of the run:

| Record | Value |
|---|---|
| `mixed_layer.ratio.<region>` | model mean over product mean; your limits file judges it |
| `mixed_layer.ratio_beside.<region>` | the same against `obs_beside` (`info`) |
| `mixed_layer.ratio_reanalysis.<region>` | model mean over the reanalysis's (`info`) |
| `mixed_layer.ratio_lower_bound.<region>` | see [mixed to the bottom](#water-mixed-to-the-bottom) (`info`) |

Each message gives both means in m, the product cells and the days; that of
`mixed_layer.ratio` also the cells judged of those with a profile, and the shares of
column-days with no mixed layer. The page writes a CSV table with one row for each region
and month: `boxes_with_profile`, `boxes_judged`, `boxes_mixed_to_bottom` (left out for that
reason), `share_to_bottom_judged`, `share_to_bottom_all`, `share_shallower_than_ref`,
`model_mean`, `product_mean` and the four ratios. No limits ship, so write your own, for
example:

```yaml
checks:
  "mixed_layer.ratio.*":
    report: {above: 2.0, below: 0.5}
    basis: "made-up numbers: use your own"
```

**The climatology** holds 12 records, one for each calendar month, on a regular longitude
and latitude grid (rows that no region reaches may be off the step). Give `obs_variable`
and `obs_beside` by their names in the file. An entry without `axes` works too: latitude,
longitude and time are then found by name or units, and the month is read from the time's
own units, also in year 1. A value equal to a field's `mask_value` attribute is missing; a
value left that is not above 0 and up to 12000 m stops the check. The `units` of
`obs_variable` and `obs_beside` must be a length, and are converted to m; units that are
not a length, or cannot be read, stop the check. Only a field with no `units` attribute
is taken to be in m.

**What is left out.** A column that does not reach `ref_depth`, or is mixed to the bottom,
is left out that day, and a product cell without a value on either side is left out of
both. A region and month with fewer than `min_cells` remaining cells is `unevaluated`. So is a month
without every day of the run exactly once: `not_due` while the run ends in it and can
still complete it, else `fault`. A record stamped at 00:00 counts for the day before.

**The reanalysis** needs daily potential temperature and salinity on depth levels, an
entry with the axes `T`, `X`, `Y` and `Z`, and a [region table](#region-tables). Its
columns whose center is in the region and inside the outline of the model's grid go
through the same steps, on the same cells of the product. The rule for water mixed to the
bottom applies to its columns too, and a cell left out on the model's side is left out of
its ratio. A reanalysis that covers only part of a region is seen in the count of cells of
its message alone. `min_cells` is 1 unless you give it.

### Water mixed to the bottom

A column mixed to the bottom has no mixed layer by this definition, so the ratio is of
stratified water. A product cell in which more than `max_mixed_to_bottom` (a tenth) of the
month's column-days are mixed to the bottom is left out of both sides for that month; the
share is of the columns that reach `ref_depth`. Where fewer than half of a region's cells
with a profile are judged, the message says that the result speaks for the region's deeper
part.

`mixed_layer.ratio_lower_bound` shows what that hides: it takes all cells with a profile
and counts each column-day mixed to the bottom at its water depth (`h` plus `zeta`). The
model's true mixed layer there is at least that deep. It judges nothing.

## Low salinity

`salinity_minimum` above gives the lowest value of one region from a mask file.
`ocean_metrics.salinity_checks:low_salinity` reads the output once and gives the lowest
salinity of the whole run, that around each of many places, and how much of the surface
around a site is fresh in each month, each with its own limit.

```yaml
pages:
  - title: "Low salinity"
    check:
      call: "ocean_metrics.salinity_checks:low_salinity"
      args:
        source: "run:child"
        places: "/data/places.yaml"
        rivers: "/data/rivers.nc"            # optional, both or neither
        rivers_listed: "/data/rivers.yaml"
        columns_below: 0                     # optional
```

The list of places (made up here) is all configuration. `points` and `sites` are each
optional:

```yaml
source: "where the numbers are from"
within_km: 60            # of a point that gives none
points:                  # the lowest salinity at each
  - {name: mouth_a, lat: 10.0, lon: 70.0, within_km: 40}
sites:                   # how much of the surface around each is fresh, month by month
  within_km: 100
  below: [19, 10]        # the first is the one the record's value counts
  at:
    - {name: site_1, lat: 12.0, lon: 71.0}
```

A place takes the wet cells whose center is within its distance; longitudes may be 0 to
360 or -180 to 180. `rivers` is the run's river-forcing file and `rivers_listed` the list
of rivers of [`rivers_expected`](#the-rivers-that-were-meant). The river cells are those
of the entries that belong to a listed river, as that check assigns them.

A large river mouth can freshen far more than the cells beside its river cells, down to
close to zero in a wet season in a correct run. Give its point `leave_out_km` to leave
every wet cell whose center is within that distance of the point out of
`low_salinity.away_from_rivers` too:

```yaml
points:
  - {name: mouth_a, lat: 10.0, lon: 70.0, within_km: 40, leave_out_km: 200}
```

The point keeps its own records, and `anywhere` and all other records take the same cells
as before. The record's message says how many wet cells were left out for the points (a
cell within several counts once, also one already left out around a river), names them, and
says of a point with no wet cell within its distance that nothing is left out for it.
`leave_out_km` without `rivers` fails the page.

No limits ship for these records. A limits file for the page:

```yaml
checks:
  low_salinity.anywhere:
    stop: {below: 0}
    basis: "made up: the biogeochemistry fails below 0"
  low_salinity.away_from_rivers:
    report: {below: 25}
    basis: "made up"
  low_salinity.surface.*:            # every point
    report: {below: 10}
    basis: "made up"
  low_salinity.surface.mouth_a:      # but this one
    report: {below: 2}
    basis: "made up: an exception"
  low_salinity.column.*:
    stop: {below: 0}
    basis: "made up"
  low_salinity.fresh_pct.*:
    report: {above: 50}
    basis: "made up"
```

Do not write one `low_salinity.*` entry: the records are salinities, shares and counts,
which one number cannot judge.

| Record | Value |
|---|---|
| `low_salinity.anywhere` | the lowest salinity of any wet cell, at any level, in any record |
| `low_salinity.away_from_rivers` | with `rivers`: the same without the river cells, the eight cells around each, and the cells within a point's `leave_out_km` |
| `low_salinity.surface.<point>` | the lowest of the top layer within the point's distance |
| `low_salinity.column.<point>` | the lowest of any level there |
| `low_salinity.fresh_pct.<site>` | one for each calendar month: the per cent of the wet cells within the distance whose monthly mean surface salinity is below the first number of `below` |
| `low_salinity.columns_below.anywhere` | with `columns_below`: the largest number of water columns below it in one record |
| `low_salinity.columns_below.<point>` | the same within the point's distance |
| `low_salinity.unusable` | `pass`, or the number of values of wet cells that are not finite or are a fill |

`where`, `when` and the message give the cell, the record and the layer (counted from 1
at the bottom) of a lowest value. Of equal values, the first record is named, then the
lowest layer. A `fresh_pct` message also has the number of cells below each number of
`below`. The table has one row for each point and one for each site and month.

A record belongs to the calendar month of its time, as the source gives it: for
[averaged output](catalogs.md#averaged-roms-output) the middle of its window, and for
output without windows where the catalog entry's
[`time_stamp`](catalogs.md#averaged-roms-output) puts it. A month is whole:

- **with averaging windows,** when the windows of its records are of one length and
  follow one another from its first to its last instant. Each may be off by an hour in
  all, and a window may reach into the next month by up to half its length (at most half
  a week) if the source goes on there. Daily, 5-day and monthly means all work; an
  annual mean, or a 30-day mean from the middle of a month, does not, and with windows
  of more than a week some months are not whole.
- **without windows** (restarts, other instants, old output), when its records are at
  most a day apart (the median spacing of the source) and at that spacing none is missing
  or extra. A single record or monthly snapshots never make one.

The monthly mean gives every record of the month the same weight. A month that is not
whole gives an `info` record with the counts, the number of records and the first and last
day, and no value, so no limit judges it. Of records at one time (two segments that both
write the record they share) only the last in the source's order counts in a monthly
mean, and the message says how many were left out. The lowest values take every record, so choose the source for what
a value should mean: daily means, or the instants of the restarts.

**A NaN or a fill** (a value of 1e30 or more in size) is left out of every number, and
`low_salinity.unusable` becomes `unevaluated` (`fault`). It hides nothing:
`anywhere` and `away_from_rivers` are still judged on the usable values, so a value under
a stop limit still stops. A point, or a month of a site, with such a value among its own
cells is `unevaluated`, and its message gives the lowest value, or the counts, of the
rest. A value below the top layer does not touch `surface.<point>` or a site, nor does one
in a record left out of the monthly mean touch a site. A `columns_below` record stays
`info` and its message says that values are not in it; it is `unevaluated` (`fault`) only
when its cells have no usable value at all in the records that count, or there is no wet
cell within the point's distance.

These are also `unevaluated` with the cause `fault`: a point or site with no wet cell
within its distance (the message says how far the nearest is); `away_from_rivers` when
the river file is missing, unreadable, on another grid, or has no river of the list, or
when `leave_out_km` leaves no cell to judge; and
every record when a file of the output is missing or empty, or cannot be read on the
way. A truncated output file and a source with no records or no dates fail the page (its
`check.page` record is `unevaluated`, `fault`), as does a mistake in either list.

### Water columns below a salinity

The lowest value does not say how widely or how often salinity goes under. Give
`columns_below` a salinity (`0`, say) to count, in the same pass, the water columns below
it: a column counts in a record when the salinity of any of its levels is strictly below
the number. Two levels of one column are one column. The count is by record: with daily
means that is by day, with several records a day it is not.

`low_salinity.columns_below.anywhere` counts all wet cells, and
`low_salinity.columns_below.<point>` those within the point's distance, as
`column.<point>` takes them. The value is the largest number of columns in one record,
`when` that record (the first of equal ones; none when the number is 0). The message also
says how many of the records read have at least one such column, and how many different
columns were below in any record. Both records are `info`, so they need no limit; a limits
file may still judge them. Of records at one time only the last counts, as in the monthly
means.

The table gets one row for each group and record with at least one column below: `kind`
`columns`, `name` (`anywhere` or the point), `when` and `columns`, the number. A record
without a row has none among its usable values: one that is not finite or is a fill is not
seen (`low_salinity.unusable` tells), nor is a record left out because another has its
time. With `columns_below` there is always a table with `kind`, `when` and `columns`,
without rows of this kind when nothing is below. No point may be named `anywhere` with
this option.

```python
from ocean_metrics.salinity_checks import low_salinity

result = low_salinity("run:child", "/data/places.yaml", columns_below=0)
result.table.query("kind == 'columns'")[["when", "columns"]]
```

## A release forcing file against its table

A run with many releases takes their positions, dates and amounts from a forcing file
made from a table. One wrong row gives a run that looks right and answers another
question. Before the run is submitted,
{func}`~ocean_metrics.release_table.compare` compares the file that the run opens with
the table, and each release's footprint with the coast.

```yaml
limits: limits.yaml
pages:
  - title: "Releases against their table"
    check:
      call: "ocean_metrics.release_table:compare"
      args:
        table: "/runs/releases.csv"
        forcing: "/runs/forcing/cdr_forcing.nc"    # the file the run opens
        grid: "/runs/grid.nc"
        start: "2012-01-01"                        # the run's period
        end: "2013-01-01"
        time_step: 600                             # seconds
        where: {run: B}                            # optional: one run's rows
        reference_date: "2000-01-01"               # optional: the run's
```

The table is a CSV file with the columns `name`, `kind` (`oae` or `dor`), `lat`, `lon`,
`depth`, `hsc`, `vsc`, `start`, `end`, and `rate` (meq/s or mmol/s) or `amount` (meq or
mmol), of which each row fills one. Both are positive; a `dor` release is negative in the
file. Dates are ISO dates without a time zone. Other columns are allowed.

**The order of the rows decides the tracers.** The n-th row picked is the file's n-th
release, the n-th `oae` row feeds `CDR_OAE_ALK<n>` and the n-th `dor` row
`CDR_DOR_DIC<n>`. A row added, removed or changed in kind renumbers the rows after it.

**The amount is what the model releases.** At each step from `start` to `end` the model
takes the last record before the middle of the step and holds it. There is no
interpolation in time: the check reads the file as a run with
`cdr_time_interpolation = .false.` does. The records must reach from `start` to `end`.

**The model reads `cdr_time` as days since the run's reference date** and ignores the
file's attributes. A `cdr_time` in another unit is refused. Give `reference_date` to
refuse a file that counts from another date; without it, the date in the file's
attributes is taken to be the run's.

No limits ship for it. A limit judges one id, and most of these values have a sign, so
give both sides:

```yaml
checks:
  release_table.rows:            {stop: {below: 0, above: 0}, basis: "made up"}
  release_table.distance:        {stop: {above: 1}, basis: "made up"}
  release_table.hsc:             {stop: {below: -0.1, above: 0.1}, basis: "made up"}
  release_table.vsc:             {stop: {below: -0.1, above: 0.1}, basis: "made up"}
  release_table.depth:           {stop: {below: -0.1, above: 0.1}, basis: "made up"}
  release_table.amount:          {stop: {below: -1e-5, above: 1e-5}, basis: "made up"}
  release_table.rate:            {stop: {above: 1e-5}, basis: "made up"}
  release_table.other_tracers:   {stop: {above: 0}, basis: "made up"}
  release_table.start:           {stop: {below: -600, above: 600}, basis: "made up"}
  release_table.end:             {stop: {below: -600, above: 600}, basis: "made up"}
  release_table.nearest_cell:    {stop: {above: 5000}, basis: "about one grid spacing"}
  release_table.land_share:      {report: {above: 5}, basis: "made up"}
  release_table.radius:          {report: {above: 1.5}, basis: "made up"}
  release_table.center_wet:      {stop: {below: 1}, basis: "made up"}
```

With `group: class`, the ids of a release's records end in the row's value of the column
`class` (letters, digits and `_`); `release_table.rows` has no ending. An entry without an
ending then judges none of them: end each in `.*`, and add an exact id for an exception.

```yaml
checks:
  release_table.amount.*:        {stop: {below: -1e-5, above: 1e-5}, basis: "made up"}
  release_table.amount.far:      {stop: {below: -1e-3, above: 1e-3}, basis: "made up"}
```

An id without a limit, such as a group nobody listed, is `unevaluated`, so a gate should
also stop on `unevaluated` (C-Star: `stop_on_unevaluated: true`).

| Record | Value |
|---|---|
| `release_table.rows` (quantity `(all)`) | releases in the file minus rows picked |
| `release_table.distance` | meters between the two centers |
| `release_table.hsc`, `.vsc`, `.depth` | file minus table, meters |
| `release_table.amount` | released minus the table's, relative to the table's |
| `release_table.rate` | the largest relative difference between the model's rate and the table's (`amount` over the time from `start` to `end`), over the steps whose middle is after `start` and not after `end` |
| `release_table.other_tracers` | the largest amount in any tracer that is not the release's own (for `oae`, the DIC of its pair too), relative to the table's |
| `release_table.start`, `.end` | seconds from the table's date to the start of the first step, and to the end of the last step, with a rate that is not 0 |
| `release_table.nearest_cell` | meters from the file's center to the center of the nearest interior cell; a limit of about one grid spacing finds a center outside the grid |
| `release_table.land_share` | percent of the weight, before the mask, on land cells |
| `release_table.radius` | root-mean-square distance of the wet weights from the center, over `hsc`; `info` without a value for `hsc = 0` |
| `release_table.center_wet` | 1 if the nearest cell is wet, else 0 |

The quantity of a release's record is its name, and `where` its position in the table. A
release that starts before the run or ends after it is judged as it is: its amount then
differs, and the message says why. The page's table has a row for each release, with these
numbers, the radius in km, and its tracer.

The footprint is taken at the file's position and `hsc`, by the model's rule: the interior
cells, their distance from the center, the weight `exp(-(distance / hsc)**2)` above 0.001,
and the nearest cell alone for `hsc = 0` or when no wet cell has that weight. These are the
horizontal weights. With `vsc` above 0 the model also scales each column by its vertical
sum, which matters in water not much deeper than the release. `cdr_relocate_to_wet_pts`
is taken to be off, its default.

These are `unevaluated` with the cause `fault`:

- Every record of a release: a blank or odd number in its row, a kind that is neither, a
  name that another row has too, a name that no release of the file's `release_name`
  has, or no release in the file at the row's position. The other releases are still
  judged. For a row of no known kind, the file's release at that place says which kind it
  counts as; if it feeds neither or both, the amounts, rates and dates of the rows after
  it are faults.
- `release_table.rate`: no step of the run has its middle inside the release's dates.
- Every record of every release: a forcing file that is missing, damaged or lacks a
  variable, whose tracers are not in the model's order, whose `cdr_time` is not in days
  or counts from another date than `reference_date`, or whose records do not cover
  `start` to `end` (the model stops then). All of these but the last also fault
  `release_table.rows`.
- The four footprint records: a grid that cannot be used.
- `release_table.rows` alone, when the table cannot be used or no row is picked.
- `release_table.rows`, also when the file's `release_name` is not the row's name; the
  message of that release's `distance` says which.

## Empty points in boundary files

The regridding that makes ROMS boundary files can leave a point of an edge without
weights. Its whole column is then zero or NaN in every record, and a model takes such a
column in the water as water without salt. Range and NaN checks can pass over a zero.
{func}`~ocean_metrics.boundary_checks.empty_points` finds these points.

```yaml
limits: limits.yaml
pages:
  - title: "Empty points in the boundary files"
    check:
      call: "ocean_metrics.boundary_checks:empty_points"
      args:
        grid: "/data/grid.nc"
        files: "/data/boundary/bry_*.nc"    # a path, a glob, or a list of them
        zero_is_a_value: [dye]              # optional: here zero is a value
```

No limits ship for it. In `limits.yaml`, to stop on a point in the water and report one
on land, where it is harmless:

```yaml
checks:
  boundary.empty_wet.*:
    stop: {above: 0}
    basis: "made up: a column without salt enters the domain"
  boundary.empty_land.*:
    report: {above: 0}
    basis: "made up: harmless, but the regridding left it"
```

It looks at every variable `<tracer>_south`, `_north`, `_west` or `_east` with the
dimensions `s_rho` and the edge's `xi_rho` or `eta_rho`, not at velocities or 2-D fields.
A point is empty in a file when its column is zero, NaN or the variable's declared fill at
every depth and in every record of that file. One empty file is enough to count it. For a
tracer named in `zero_is_a_value`, such as a dye that is zero at the edge, a zero does not
count. A zero is exactly zero: in a file packed with a scale and an offset it can go unseen.

| Record | Value |
|---|---|
| `boundary.empty_wet.<side>` | for each tracer, the wet points of the edge that are empty in at least one file |
| `boundary.empty_land.<side>` | the same for land points |
| `boundary.files` | the number of files read |

The message of a count gives the number of files with an empty point, the first of them,
and up to five points by their index along the edge (from 0), longitude and latitude. The
page's table has a row for each side and tracer.

These are `unevaluated` with the cause `fault`, and the other files are still judged:

- `boundary.files`, naming each: a pattern that matches no file; a file that is missing,
  empty, cut short or without a tracer field; an edge whose length is not the grid's; a
  field of three or more dimensions that is not on `s_rho` and the edge's dimension, or
  that holds no numbers.
  Nothing of such a file is counted. A grid file that cannot be read gives this record
  alone.
- `boundary.empty_wet.<side>` and `boundary.empty_land.<side>`, for a tracer that a file
  holds on one side but not on another side that it has. The counts from other files
  stand beside them.

Sides and tracers are compared within a file, not between files: a file without a side, or
without a tracer on every side, gives no record, even if other files have it. The table's
`files` column shows how many files hold each field.

## A file beside bottle samples

`ocean_metrics.bottle_checks:beside_bottles` compares one record of a ROMS file (an
initial-conditions file, a restart, other output) with bottle samples, and gives the
mean and root-mean-square of **file minus bottle** in each region and depth band.

What to give it:

- `file`: the ROMS file, with `variable` (mmol/m3 or meq/m3), `temp`, `salt` and
  `ocean_time` on `s_rho` levels; without `zeta`, the sea surface is taken as 0.
- `grid`: its grid file.
- `bottles`: a netCDF file of one-dimensional variables of one length, such as GLODAP's
  merged master file: `latitude`, `longitude`, `depth` (m, positive down), `year`,
  `month`, `day`, your `value` column (umol/kg) and its `flag` column; `cruise` is
  counted if it is there. A missing `day` counts as the 15th. Longitudes may be
  -180 to 180 or 0 to 360 in either file.
- `regions`: a region table, as for the [region checks](#region-checks).
- `bands`: `{"0_50": [0, 50]}`, in meters, both ends included. In YAML, quote the
  names: `0_50` without quotes is read as a number, not a name.
- `within_km`, `min_samples`, and if you like `flags` (default `[2]`), `within_years`
  (calendar years either side of the record's date) and `record` (-1 is the last).

```yaml
limits: limits.yaml
pages:
  - title: "Alkalinity beside bottles"
    check:
      call: "ocean_metrics.bottle_checks:beside_bottles"
      args:
        file: /runs/forcing/initial_conditions.nc
        grid: /runs/forcing/grid.nc
        bottles: /data/GLODAPv3_Merged_Master_File.nc
        variable: ALK
        value: talk
        flag: talkf
        name: alk
        bands: {"0_50": [0, 50], "200_1000": [200, 1000]}
        regions: /runs/regions.yaml
        within_km: 12
        min_samples: 5
        within_years: 7
```

Each sample is compared with the nearest ocean cell (never one of the grid's outermost
ring; it may lie across a strip of land), and counts in every region that holds that
cell. The comparison is at the sample's depth below the file's sea surface: linear between the two levels
around it, and the top or lowest level's value above or below them. The file is
converted to umol/kg with the in-situ density (TEOS-10) of its own temperature and
salinity. A sample farther than `within_km` from an ocean cell, or deeper than its
cell's bottom, is left out and counted.

The records, for each band and region:

| Record | Value |
|---|---|
| `bottles.mean.<name>.<band>.<region>` | mean of file minus bottle, umol/kg |
| `bottles.rms.<name>.<band>.<region>` | root of the mean square of the same differences |
| `bottles.read.<name>` | the number of samples used (`info`); the message counts those passed over, by reason |

The first two have no level: your [limits](#limits) decide it.

```yaml
checks:
  bottles.mean.alk.0_50.bay_a:
    report: {below: -7, above: 7}
    basis: "Made-up numbers: choose your own."
  bottles.rms.alk.0_50.*:
    report: {above: 12}
    basis: "Made-up numbers: choose your own."
```

With fewer than `min_samples`, a band and region is `unevaluated`. A file that cannot be
read, a missing variable, a value that is not finite in a needed cell, or no sample
within `within_km` of the grid makes every record `unevaluated` with the cause `fault`.
The page's table has a row for each band and region, with the largest difference and
where it is.

## Two runs compared

Two checks say whether two runs are the same where they should be: their files to the
last bit, such as the restart of a run made in two segments against that of the same run
made in one, or input files made twice for the same months; and their namelists, such as
those of runs that must share their physics.

### Files equal to the last bit

{func}`~ocean_metrics.run_compare.equal_files` compares every variable of netCDF files,
time variables included.

```yaml
limits: limits.yaml
pages:
  - title: "One segment against two"
    check:
      call: "ocean_metrics.run_compare:equal_files"
      args:
        files: "/data/two_segments/rst.nc"       # a file, folder, glob, or list of them
        reference: "/data/one_segment/rst.nc"
        skip: [time_step]                        # optional: variables left out
        record: last                             # optional: only the last record of each
```

```yaml
checks:
  equal_files.differ:
    stop: {above: 0}
    basis: "made up: a restart must be read back exactly"
```

A folder means its `*.nc`. The files of each entry are sorted by name, and the two sides
are then paired **by their order, not by matching names**; the table shows the pairs.
Values are compared as stored, without masking or scaling: a NaN equals the same NaN,
and -0.0 is not 0.0. **Attributes are not compared**, so two files with other units,
fill values or scale factors can pass. `skip` leaves out variables such as a counter of
how the run was cut. `record: last` compares the last record along the record dimension
(the unlimited one, or else that of `ocean_time`), so a file with two records can stand
against one with one.

| Record | Value |
|---|---|
| `equal_files.differ` | the variables that differ, over all pairs |
| `equal_files.compared` | the variables compared; the message gives the pairs, the values and what was skipped |

The table has a row for each pair and variable: its cells, the cells that differ, the
largest absolute difference (`inf` where only one of the two is NaN), and its place as
indices from 0.

Could not evaluate, never a pass: a file that is missing, empty or unreadable, that
holds groups, or is on both sides; sides with different numbers of files; a variable
that only one file has, that holds no value, or of another shape, type or dimension
names; another `ocean_time` (both are given, also when `ocean_time` is in `skip`); a
name in `skip` that no file has; and nothing compared. A difference found in the rest
still counts.

### Namelists equal but for what may differ

{func}`~ocean_metrics.run_compare.namelists` compares Fortran namelist files key by key.
It needs `f90nml` (the `namelists` extra).

```yaml
limits: limits.yaml
pages:
  - title: "The tide runs against the control"
    check:
      call: "ocean_metrics.run_compare:namelists"
      args:
        files:                       # label: path; the others are compared with the first
          control: "/runs/control/namelist.nml"
          tides: "/runs/tides/namelist.nml"
        may_differ: [bottom_drag.zob, "forcing_files.*"]  # names or patterns
        must_agree: [time_stepping.dt]                    # names: present and equal
        expected:                                         # values a file must have
          "*": {time_stepping.ndtfast: 30}                # every file
          tides: {bottom_drag.zob: 2.0e-2}                # this one
```

```yaml
checks:
  namelists.differ:
    stop: {above: 0}
    basis: "made up: the runs must share their physics"
  namelists.not_expected:
    stop: {above: 0}
    basis: "made up: the settings the runs were planned with"
```

Keys are `group.key`, without regard to case. A key or group that one file lacks is a
difference, shown as `absent`. Numbers are equal by value (`86400` and `86400.0`), text
exactly, logicals as logicals, lists by length and element; comments and layout do not
count. Some ways to write the same value still count as a difference: trailing nulls
(`1, 2,,` and `1, 2`), `.f` for `.false.`, a repeated null (`2*`) and a single one, a
text continued over a line, and the elements of a 2-D array given one by one
(`x(1,1)=1, x(2,1)=2`) beside a flat list. A name in `must_agree` must agree also where `may_differ`
covers it, and a label's own entry in `expected` overrides that of `"*"`. In YAML, write
an exponent with a dot and a sign, `2.0e-2` or `1.0e+4`: `2e-2` is read as text. Paths
and values can be `{placeholders}`; labels and the names inside `expected` cannot.

| Record | Value |
|---|---|
| `namelists.differ` | the keys that differ and are not allowed to |
| `namelists.not_expected` | the `expected` values not met; only with `expected` |
| `namelists.compared` | the keys compared; the message gives the allowed differences and the patterns that match nothing |

The table has a row for each key that differs, with the value of every file.

Could not evaluate, never a pass: a file that is missing, has no group or cannot be
parsed; fewer than two files; two labels for one file; and a name in `must_agree` or
`expected` that no file has. So is a file that the parser would read only in part: a
group or key given twice, a group with no closing `/`, more values than a subscript
takes (`x(1) = 1, 2`; write `x(1:2) = 1, 2`), or a number with a kind suffix (`1_8`,
which the parser reads as 18; a text may hold one). Some namelists that the parser reads
right are refused too: a key given in several sections (`x(1:2)=` and `x(3:4)=`,
`x(:,1)=` and `x(:,2)=`), or one by one from an element below 0. Only single elements,
such as `x(1)=` and `x(2)=`, may be given one by one.

## Transport through a strait

`ocean_metrics.section_checks:section_transport` asks how much water leaves through a
strait below a given depth, how salty it is, and how salty the inflow is, averaged over
the last `days` model days (default 30).

It reads two streams of the run: daily means of `u` and `v` (`_avg`; `u`, `v` and the
times are enough) and of `salt` and `zeta` (`_cdr`). One source holding all four works
too. Layer thickness always comes from the salinity source's `zeta`. As for the
[budget check](#budget-check-for-a-cdr-run), build each stream's references with the
grid file.

**Which days.** Give `restart`, a source of the run's restart files (`_rst`; only their
times are used), whenever the check gates a run. The days then end on the last full day
before the last restart, and all four records are `unevaluated` when either stream ends
on another day. This works when the run writes a restart at its end, and none is missing;
the first limit below says what gets past it. Without `restart` the days end on the
latest day in either stream. If both streams then stop early, the days move back with
them and can still pass: read the first and last day in the first record.

Both streams must hold every one of the `days` days, so for February give the month
before as well. Each record is taken for the mean of one day; how long it was averaged
is not tested.

```yaml
pages:
  - title: "Outflow through the strait"
    check:
      call: "ocean_metrics.section_checks:section_transport"
      args:
        velocity: "run:avg"
        salinity: "run:cdr"
        restart: "run:rst"
        start: [10.0, 35.0]   # lon, lat
        end: [10.0, 35.6]
        split_depth: 50       # m, positive
```

**Which faces.** The section is a run of velocity faces on a single grid line: a column
of `u` faces or a row of `v` faces. Of all of them, the one is used whose larger miss of
the two end points is smallest. Each end takes its nearest face on that line, and must be
within one grid cell of it, across the line and along it; no other line is tried. So the
two points pick a straight line *of the grid*: on a rotated grid it need not be the
straight line between them. Faces with land on either side are left out.

**Which way is out.** Positive (outflow) is to the right of a line walked from `start` to
`end`; swapping the ends swaps outflow and inflow. The first record's message names the
line and its index range, the two misses, the wet faces and their length, the days, and
the positive direction (for example `+u, toward increasing xi`). Read it once for a new
section.

For each face and layer, the volume transport is the mean velocity times the mean layer
thickness over the days (not the mean of their product), times the face length from `pm`
or `pn`. The salinity of a transport is the salt it carries (the mean of salinity times
velocity times thickness) divided by that transport. A layer is deep when the center of
its mean thickness is below `split_depth`.

| id | value |
|----|-------|
| `section.deep_outflow` | Sv leaving below `split_depth`; 0.0 when nothing does |
| `section.outflow_salinity` | salinity of that water |
| `section.outflow_minus_inflow_salinity` | the outflow salinity minus the inflow salinity |
| `section.inflow_salinity` | salinity of all inflow, at any depth |

No limits ship for them, so give one to all four
([Levels and the verdict](#levels-and-the-verdict)), for example:

```yaml
checks:
  section.deep_outflow:
    stop: {below: 0.1}
    basis: "The deep outflow must not have collapsed."
  section.outflow_salinity:
    report: {below: 39}
    basis: "The outflow should be the basin's salty deep water."
  section.outflow_minus_inflow_salinity:
    report: {below: 2}
    basis: "The strait should export salt."
  section.inflow_salinity:
    report: {above: 38}
    basis: "The inflow should be open-ocean water."
```

All four are `unevaluated`, and say why, when:

- the end points are not on one grid line, are nearest the same face, or no face between
  them is wet;
- one of the `days` consecutive days is missing from either stream;
- with `restart`, either stream does not end on the last full day before the last restart;
- `u` (or `v`), `salt` or `zeta` is not finite or is a fill on a wet face;
- no layer on the section has its center below `split_depth`.

Their [`cause`](#levels-and-the-verdict) is `fault` where a file may be missing or a
record was never written: a day is missing after the first day of either stream, a stream
does not end where `restart` says, a restart is no later than the first day of output, or
a field has no usable value on a day. The rest have none. That includes a run younger
than `days` days, which looks like one whose first files are lost: run this check from
the first segment that has them, or leave `stop_on_unevaluated` off.

With no outflow below `split_depth`, the outflow salinity and the difference are
`unevaluated`; with no inflow, the inflow salinity and the difference are. A source that lacks a
variable or the grid, or two sources on different grids, fails the page.

What it cannot see:

- **A run whose restarts stop early too.** `restart` gives the last restart written, not
  the day the run was meant to reach. If a run was set too short, or stopped after one of
  several restarts and its averages end there as well, or if a whole month of files is
  missing, the days move back and can still pass. Write one restart, at the end of each
  part of the run, and check that every part has its files.
- **A short event.** Everything is a mean over `days` days.
- **Whether the transports close a budget.** It is not compared with the salt or volume
  budget of the basin behind the strait.

## Net transport by month

`ocean_metrics.section_checks:net_transport` gives the net volume transport above a given
depth through a line, for each month asked for, from the run's daily means of `u`, `v`
(`velocity`) and `zeta` (`surface`). One source holding all three works too; both need the
grid.

```yaml
pages:
  - title: "Upper transport through the gap"
    check:
      call: "ocean_metrics.section_checks:net_transport"
      args:
        velocity: "run:avg"
        surface: "run:cdr"
        start: [10.0, 35.0]   # lon, lat
        end: [10.0, 35.6]
        above_depth: 150      # m, positive
        first_month: "2012-01"
        last_month: "2012-12"
        season: {higher: [5, 6, 7, 8], lower: [1, 2, 11, 12]}   # optional
```

The faces and the positive direction (to the right of a line walked from `start` to `end`)
are chosen as for [transport through a strait](#transport-through-a-strait). The first
month's message names them: read it once for a new line.

A day's transport is that day's velocity times that day's layer thickness times the face
length, summed over faces and layers, and a month's value is the mean over its days. The
depth is measured from z = 0, not from the moving surface. A layer that the depth cuts
counts with the share of its thickness above it, and where the bottom is shallower than
the depth, everything counts. Each month's message also gives the transport each way (every
face and layer of every day by its own sign, averaged over the days): the value is their
difference.

| id | value, Sv |
|----|-----------|
| `section.net_transport` | one record a month; `quantity` is the month, `YYYY-MM` |
| `section.net_transport_mean` | the mean of the months' values, each month weighing the same |
| `section.net_transport_season` | with `season`: the mean of the months in `higher` less that of the months in `lower` |

No limits ship for them, so give your own
([Levels and the verdict](#levels-and-the-verdict)). One limit on
`section.net_transport` judges every month:

```yaml
checks:
  section.net_transport:
    report: {above: 20}
    basis: "No month should be far outside what the passage can carry."
  section.net_transport_mean:
    report: {below: 1}
    basis: "The upper water should flow through on the whole."
  section.net_transport_season:   # only with season
    report: {below: 0}
    basis: "The transport should be larger in May to August than in winter."
```

A month is `unevaluated` when a day of it is missing from either source, or when `u` (or
`v`) or `zeta` is not finite or is a fill on a wet face on one of its days; the other months
keep their values. The mean and the season are `unevaluated` when a month they need is. All
records are when the end points do not make a section, as for a strait. The
[`cause`](#levels-and-the-verdict) of a month is `not_due` when the only days missing are
after the last day of both sources, as in a month the run has not reached. It is `fault` when
a day is missing that lies between the first and the last day of either source, or when a
field has no usable value on a day. The mean and the season are a `fault` if a month they need
is, and `not_due` if every month they lack is.

**What it does not see.**

- **How long a record's average is.** Each record is taken as the mean of its whole day, so
  a short first record counts as a day. A short last record, or a day split between two
  files, stops the check with "records … both fall on …".
- **What varies within a day.** The velocity's daily mean times the thickness of the surface's
  daily mean leaves out what the two do together within a day, as a tide does.

## A mixed layer under steady cooling

`ocean_metrics.column_checks:free_convection` reads how fast a mixed layer deepens in a box
that is the same everywhere across it, cooled steadily from a start whose temperature falls
evenly with depth. A layer of depth `h` at time `t` since the start gives
`c = h^2 x G x rho0 x cp / (B x t)`, with `B` the heat loss and `G` the start's fall of
temperature with depth. It needs the run's daily means of `temp`, `hbls` and `zeta`, with
their averaging windows (`avg_begin_time`, `avg_end_time`) and the grid (Vtransform 2), and
the run's initial file.

```yaml
pages:
  - title: "Deepening under steady cooling"
    check:
      call: "ocean_metrics.column_checks:free_convection"
      args:
        source: "box:avg"            # daily means, with the grid
        initial: "box_initial.nc"    # a path
        heat_loss: 120               # W/m2, positive
        temperature_fall: 0.02       # C/m, at the start
        rho0: 1025                   # the model's own
        cp: 3990                     # the model's own
        between: [20, 50]            # m, whose level thickness is reported
        # days: [4, 8]               # day 1 begins at the start
        # reference_depth: 10        # m
        # drop: 0.02                 # C
        # warmed_above: 150          # m, for c_heat; every level without it
```

The grid of the source must be on the output's cells. A periodic box's grid file has one
more cell on every side: give its `refresh.sources` entry, or its ROMS catalog entry,
[`grid_rim: true`](catalogs.md#grid-rim). The initial file may have the same cells, or one
more on every side; those are left out, and the messages say so.

Each day is read from the mean over the wet cells, with `t` the time from the start to the
middle of the day and depths below that day's surface. Each `c` is the mean over the days,
and the message of a record gives every day's values.

| `id` | What the value is |
|---|---|
| `convection.c` | `c` with `h` the depth at which the temperature is `drop` below that at `reference_depth`, between levels by a straight line |
| `convection.c_hbls` | `c` with `h` the daily-mean `hbls` |
| `convection.c_heat` | `2 (sqrt(g) + sqrt(1 + g))^2`, with `g` the sum of (temperature less the start's) times thickness over the levels warmer than at the start, over the heat lost at the surface, `B t / (rho0 cp)`; its message gives that sum, G, each day and the part of it from levels deeper than `2 h` |
| `convection.apart` | the largest of the three less the smallest |
| `convection.spread` | the largest temperature difference across the box, on one level, on any of the days (C); the other records mean little unless it is nearly 0 |
| `convection.heat` | the heat lost by the column since the start over `B t`, the mean over the days |
| `convection.layer_thickness` | two records, `quantity` `thinnest` and `thickest`: of the levels with centers between the `between` depths, with the surface at rest (m) |

**Warming far below the layer.** `c_heat` counts every level warmer than at the start.
Background mixing warms the levels where the start's gradient ends, or at a closed bottom,
by the diffusivity times the gradient, without end. That heat is not the layer's, and it can
become a large part of G. `warmed_above:`, a depth in m, counts only the levels whose centers lie
above it (below each day's surface). Set it well below the layer, at twice its last depth or
more: the water the layer draws in warms the levels just below `h`, and a depth that leaves
those out makes `c_heat` too small. One that does not lie below the layer's depth on each day makes
`c_heat` `unevaluated`. There is no default, and each day's message says how much of G lies
below `2 h`.

The limits below are made up; take yours from what your case should give
([Limits](#limits)):

```yaml
checks:
  convection.c:
    report: {below: 1.5, above: 4}
    basis: "The range this scheme should give."
  convection.c_hbls:
    report: {below: 1.5, above: 4}
    basis: "The same range for the model's own depth."
  convection.c_heat:
    report: {below: 1.5, above: 4}
    basis: "The same range from the heat gained below."
  convection.apart:
    report: {above: 0.3}
    basis: "The three readings should agree."
  convection.spread:
    stop: {above: 0.001}
    basis: "A box that is not uniform has no single mixed layer."
  convection.heat:
    report: {below: 0.99, above: 1.01}
    basis: "The column loses what the surface takes."
  convection.layer_thickness:
    report: {above: 10}
    basis: "The levels must resolve the layer."
```

A record is `unevaluated`, and says why, when what it needs cannot be had:

- a day is missing, or its record is not a mean over the whole day;
- the source does not say over which time its records are means (`avg_begin_time` and
  `avg_end_time` are absent, or only fills);
- `temp`, `hbls` or `zeta` is missing, or is not finite or is a fill on a day;
- the initial file, its time or its temperature is missing or unusable;
- the layer has not formed (the temperature at `reference_depth` has not fallen by more
  than `drop` since the start, or, for `c_hbls`, `hbls` is not above 0 in some wet cell),
  or it reaches the bottom;
- for `c_heat`, `warmed_above` does not lie below the layer's depth;
- `reference_depth` is not between the level centers, or no level center lies between the
  `between` depths.

The [`cause`](#levels-and-the-verdict) is `not_due` when the only days missing are after the
source's last, and `fault` when a day is missing before that, when the source does not say
what its records are means over, when a file or a field is missing, or when a field has no usable value. The rest have none. A source without the grid,
a run that does not start at midnight, and an initial file whose cells or levels do not fit
the output fail the page.

**What it does not see.**

- **Whether the box is the case you say.** `heat_loss`, `temperature_fall`, `rho0` and `cp`
  are taken as given; only `convection.heat` compares the first with the run.
- **What varies within a day**, and any day outside `days`.

## Tides at gauges

`ocean_metrics.tide_checks:tides_at_gauges` fits the tides in the model's hourly sea level
at the wet cell nearest each gauge of a list, and compares them with the gauges' published
constants. It needs [pyFES](variable-specs.md#tides).

**1. Write the gauge file**, with the constants from an atlas of tide gauges:

```yaml
units: cm                       # of every amplitude below
source: "the atlas, its version and its DOI"
gauges:
  - name: north_pier            # letters, digits, _ and -
    lon: 10.21
    lat: 0.60
    region: upper_bay
    use: judge
    type: Coastal
    observations: 100000
    constants:                  # [amplitude, Greenwich phase lag in degrees]
      M2: [100.0, 200.0]
      S2: [30.0, 240.0]
      N2: [20.0, 170.0]
      K1: [10.0, 50.0]
      O1: [8.0, 20.0]
      K2: [8.0, 235.0]
      P1: [3.0, 45.0]
  - name: old_chart             # amplitudes alone: compared, never judged
    lon: 10.60
    lat: 0.61
    region: upper_bay
    use: amplitude
    constants: {M2: 80.0}
```

`use` is `judge`, `report` (compared, and left out of the judged numbers; say why in `note`)
or `amplitude`. Any length works as `units`; anything else is refused.

**2. Look at which gauges the grid keeps**, before the run if you like:

```python
from ocean_metrics.tide_checks import gauge_list

table = gauge_list(
    "grid.nc",
    "gauges.yaml",
    types=["coastal"],
    judge_within_km=15,
    report_within_km=25,
    apart_km=10,
)
table.groupby(["region", "use"]).size()
```

A gauge is left out if its type is not in `types` (unless the file gives it a
`despite_type`, the reason to use it all the same), if it is outside the grid, or if its
nearest wet cell is farther than `report_within_km`. Of two gauges within `apart_km` the one
with more `observations` is kept. One farther than `judge_within_km` from its cell is only
reported. The column `why` gives the reason.

Read every row that is `left out` or `reported`. A longitude with the wrong sign or a
misspelled type shows only here: the number of judged gauges, which step 4 asks a limit for,
guards the list from then on, and says nothing about a gauge it never counted.

**3. Add the page.** The source of the hourly output must be built with `keep: all`. Where a
run was made in segments, two of them write the record they share, and only then can the
check compare the two:

```yaml
defaults:
  gauges: /project/gauges.yaml
refresh:
  catalog: catalogs/run.yaml
  sources:
    - name: sea_level
      files: /runs/test/output/output_his.*.nc
      grid: /runs/test/input/grid.nc
      ref: refs/sea_level.parquet
      keep: all
pages:
  - title: "Tides at the gauges"
    check:
      call: "ocean_metrics.tide_checks:tides_at_gauges"
      args:
        source: "run:sea_level"
        gauges: "{gauges}"
        units: m                     # of zeta, if the file names none
        tides_from: "2012-01-01"     # when the run's tidal forcing begins
        spin_up_hours: 48            # left out after that
        end: "2012-02-05"            # the date the run was to reach
        min_days: 29
        min_share: 0.95
        types: [coastal]
        judge_within_km: 15
        report_within_km: 25
        apart_km: 10
        judged: [M2, S2, K1, O1]
        judged_ratios: [M2]
        reported: [N2]
```

**4. Give the limits**, one entry for each record in the first five rows below, so two for
every region. The first is the number of judged gauges you read in step 2:

```yaml
checks:
  tide.judged_gauges:
    stop: {below: 12}
    basis: "A gauge that drops out of the list must not go unseen."
  tide.pooled_error:
    stop: {above: 0.30}
    basis: "The tide must be right to within 30 % of its size."
  tide.pooled_amplitude_ratio.M2:
    stop: {below: 0.80, above: 1.20}
    basis: "A weak M2 alone does not show in the error."
  tide.region_error.upper_bay:
    report: {above: 0.30}
    basis: "A region outside the limit is looked at."
  tide.region_amplitude_ratio.upper_bay.M2:
    report: {below: 0.80, above: 1.20}
    basis: "A region outside the limit is looked at."
```

| id | value | without a limit |
|----|-------|-------|
| `tide.judged_gauges` | how many gauges are judged; the message counts them by region and says why others are not | `unevaluated` |
| `tide.pooled_error` | the error `E` over all judged gauges | `unevaluated` |
| `tide.pooled_amplitude_ratio.<constituent>` | model amplitude over observed, all judged gauges | `unevaluated` if in `judged_ratios`, else `info` |
| `tide.region_error.<region>` | `E` over a region's judged gauges | `unevaluated` |
| `tide.region_amplitude_ratio.<region>.<constituent>` | the ratio over a region's judged gauges | as for the pooled ratio |
| `tide.without_largest_error` | `E` over all judged gauges but the one with the largest share of the error; the message names it | `info` |
| `tide.without_largest_amplitude_ratio.<constituent>` | the ratio over the same gauges, for `judged_ratios` | `info` |
| `tide.pooled_error_true_dates` | `E` with the nodal factors of the record's own dates | `info` |
| `tide.gauge_error.<gauge>.<constituent>` | the size of the difference over the observed amplitude; the message has both tides, the cell, its distance and its depth | `info` |
| `tide.gauge_amplitude_ratio.<gauge>.<constituent>` | the ratio at one gauge, for `judged_ratios` and for `use: amplitude` | `info` |
| `tide.gauge.<gauge>` | none: this gauge could not be evaluated, and why | |

**The error.** Each constituent is a complex number, amplitude and Greenwich phase together,
and `E` is the root of the summed squared differences, model minus observed, over the root of
the summed squared observed amplitudes. A tide right in amplitude and 20 degrees late has
`E` = 0.35. If only one constituent is wrong, `E` is its error times its share of the
tide, so a weak M2 needs the amplitude ratio to show. That is the root of the summed squared
model amplitudes over that of the observed ones.

**The second reading.** `E` weighs a gauge by the square of its amplitude, so one gauge with
a large tide can decide it. The two `tide.without_largest_*` records give the pooled numbers
again without the judged gauge that has the largest share of the summed squared differences,
and say which it is, its share and how many gauges are left. If the two readings fall on
either side of your limit, the verdict hangs on that gauge. They stop nothing unless you
give them a limit of their own. The column `error_share` of the check's table has every
judged gauge's share, 0 to 1, the same in each of its rows. With a single judged gauge there
is no second reading: its records say so and stop nothing, with a limit or without, so keep
the limit on `tide.judged_gauges`.

**Several runs on the same gauges.** The gauge with the largest share may differ from run to
run. To compare the runs, list the gauges to do without in the check's `leave_out`, the same
list for each run:

```yaml
        leave_out: [north_pier]
```

A gauge named there is reported at most, and so is every gauge within `apart_km` of it, so
that no neighbor is judged in its place. `gauge_list` takes `leave_out` too.

**The fit** is a joint least-squares one over all constituents, with a mean and a trend. A
record shorter than 183 days cannot tell K2 from S2 or P1 from K1, so K2 and P1 are tied to
them by the gauge's own constants, which the gauge file must then have. At a `use: amplitude`
point there is nothing to tie them by, so the model's S2 has K2 in it and its K1 has P1.
Hourly means are corrected for the averaging. The first record's message says which of
these applied, and what the sea level's values were taken to be. A tide that the model has
and the fit does not leaks into its neighbors: if the forcing has Q1, `reported: [N2, Q1]`
keeps it out of O1.

**Nodal factors.** Tidal forcing made by roms-tools holds the 18.6-year nodal factors fixed at
the model's reference date, and the model's tide keeps them. The fit therefore uses those of
the reference date of the source's time axis, or of `nodal_date`.
`tide.pooled_error_true_dates` says what the factors of the record's own dates would
give, and by how much the two differ.

**When it cannot say.** The errors and ratios of the first five rows are `unevaluated`, the
second reading with them, and their [`cause`](#levels-and-the-verdict) is one of two:

- `not_due`: the record is unbroken and still shorter than `min_days`. Only without `end`,
  when the check cannot know how far the run was to go.
- `fault`: fewer than `min_share` of the hours are there, up to `end` if it is given, the
  record is shorter than `min_days` with `end` given, or no judged gauge is left. When every
  judged gauge is lost to a NaN or a fill in some records only, there is no cause.

Fewer missing hours than that are allowed, wherever they are: a lost day in a month passes,
and the first message says how many of the hours are there.

A gauge cannot be evaluated when the sea level at its cell is not finite or is a fill, when
two records of one time differ there, or when the gauge file lacks a constant it needs. The
others are judged without it, the messages name it, and its `tide.gauge.<gauge>` keeps the
verdict from being a pass: with the cause `fault`, or with none when only some of the sea
level's records are not finite or a fill. A missing file, a unit that is not a length, or a mistake in the
gauge file, such as a name given twice, fails the page. Model output with no records at all
ends the suite with an error before any page.

What it cannot see:

- **A run that stopped early, without `end`.** The check then takes the record to be
  all there is so far.
- **An older run read by mistake.** When a `refresh:` source's files are missing, the catalog
  keeps the entry it had. Give every run a catalog of its own.
- **Records that differ away from the gauges.** Two copies of a record are compared at the
  gauges' cells only.
- **Whether a gauge's constants are right.** They are used as the file gives them.

## The rivers that were meant

A tool that makes river forcing moves each river of a global dataset to the nearest coast
cell of the model. A river can get lost on the way, enter somewhere else, or carry the wrong
water. `ocean_metrics.river_checks:rivers_expected` compares a river-forcing file made by
roms-tools with a list of the rivers you meant, before a run starts with it.

**1. Write the list**, with positions and flows from a source of your own:

```yaml
source: "where the numbers come from"
within_km: 60                   # how far from its position a river may enter
total: 6000                     # m3/s, of all rivers together; may be left out
rivers:
  - name: broad_river           # letters, digits, _ and -
    lat: 1.50
    lon: 10.60
    discharge: 4000             # m3/s, the mean over the check's window
    within_km: 80               # its own, for a river spread along the coast
    cells: 4                    # how many cells it was to enter by
    tracers:                    # one number, or twelve, January first
      ALK: [2000, 2000, 2000, 2000, 2000, 1000, 1000, 1000, 1000, 1000, 2000, 2000]
      DIC: 1500
    tracers_within_km: 40
  - {name: narrow_river, lat: 0.50, lon: 11.50, discharge: 800}
areas:                          # where hardly any water may enter
  - {name: closed_bay, lat: 1.0, lon: 13.5, within_km: 40}
  - {name: lagoon, polygon: [[12.0, 0.2], [12.4, 0.2], [12.4, 0.6]]}   # [lon, lat]
```

Only `name`, `lat`, `lon` and `discharge` are needed for a river, and a `within_km`, its own
or the list's. The `discharge` can come [from the dataset](#expected-flows-from-the-dataset)
instead, for a window of any year.

**2. Add the page.** `files` is a path, a list or a glob; several files are joined along
`river_time`:

```yaml
pages:
  - title: "The rivers"
    check:
      call: "ocean_metrics.river_checks:rivers_expected"
      args:
        files: /project/input/rivers.nc
        grid: /project/input/grid.nc
        expected: /project/rivers.yaml
        start: "2012-01-01"
        end: "2013-01-01"            # not included
```

`tracers_start` and `tracers_end` give the tracers a window of their own.

**3. Give the limits**, one entry for each record in the first six rows below, so one for every
river, area and tracer. Some of them:

```yaml
checks:
  rivers.flow_ratio.broad_river:
    stop: {below: 0.7, above: 1.5}
    basis: "One year may differ from the long-term mean by this much."
  rivers.farthest_cell_km.broad_river:
    stop: {above: 120}
    basis: "The river is spread over its delta and no farther."
  rivers.largest_cell_flow:
    stop: {above: 2000}
    basis: "More water in one cell makes the run fail."
  rivers.largest_unlisted_flow:
    stop: {above: 300}
    basis: "A river this large belongs in the list."
  rivers.area_flow.closed_bay:
    stop: {above: 50}
    basis: "The bay is closed in the model."
  rivers.tracer_error_pct.broad_river.ALK:
    stop: {above: 2}
    basis: "The file was to have the listed values."
```

| id | value | without a limit |
|----|-------|-------|
| `rivers.flow_ratio.<river>` | the river's mean flow in the window over its `discharge`; 0 for a river that is not there, and the message says where the nearest water is | `unevaluated` |
| `rivers.farthest_cell_km.<river>` | from the river's position to its farthest cell; no record for a river that is not there | `unevaluated` |
| `rivers.largest_cell_flow` | the largest flow into one cell when every listed river carries its `discharge`, in m3/s; the message has the flow in the window too | `unevaluated` |
| `rivers.largest_unlisted_flow` | the largest entry that belongs to no listed river, in m3/s | `unevaluated` |
| `rivers.area_flow.<area>` | the largest of those that has a cell in the area | `unevaluated` |
| `rivers.tracer_error_pct.<river>.<tracer>` | the largest difference of any calendar month from the listed concentration, in per cent | `unevaluated` |
| `rivers.total_flow` | the flow of all entries, beside `total` | `info` |
| `rivers.without_carbon` | the flow of the entries whose water never has any ALK or DIC, for a file with both tracers; the message counts them | `info` |

The check's table has a row for every river cell, the largest flow first: the river or area
it belongs to, the entry's ID and name, its place, its distance, its share of the river, its
flow in the window and when the river carries its `discharge`, and the largest difference of
each listed tracer.

**Whose water it is.** roms-tools merges the stations that share a cell into one river named
after one of them, so the check goes by cells and not by names. An *entry* is one ID of
`river_index` with all its cells. It belongs to the listed river that is nearest to it, by
the mean distance of its cells weighted by their share of the water, if at least one of the
cells is within that river's `within_km`. Otherwise it belongs to none, also when a river
farther away would reach it. A river's flow is that of all its entries.

**Choose `within_km` with the neighbors in mind.** Small rivers near a missing one count as
its water, and enough of them hide that it is missing. The table shows who they are: add up
the flow of a river's entries without the largest. If that alone passes your lower limit on
the ratio, make the distance smaller. A river spread over several cells needs a distance that
reaches all of them, because a cell it shares with another station is an entry of its own.

**The largest cell** is judged at the listed flow, so that a file for a dry year does not
hide what a normal one would bring. If a river's main entry is missing, its small neighbors
are scaled up to the whole river, and this number means nothing until the ratio is right.

**Tracers.** The mean over a river's cells is judged, weighted by their flow in each record,
because a cell at the edge can hold the water of other stations too. These are the cells of
the river's own entries, or, with `tracers_within_km`, all cells within that distance,
whoever they belong to; the message says how much of the river's water is in entries with no
cell there, which are not judged. Any tracer of the file can be listed, by its `tracer_name`.
A month that has no records in the window is not judged, and the message names it.

**When it cannot say.** All records are `unevaluated` with the
[`cause`](#levels-and-the-verdict) `fault` when:

- a file or the grid is missing, damaged or of another shape, or a variable is missing;
- the time axis is a climatology, which has no real dates;
- the records do not cover the window: two of them are farther apart than the file's usual
  step (by more than a quarter), or the window's start or end has none;
- a flow in the window is negative or not finite, or a concentration the check reads is not
  finite where there is flow;
- two files have different rivers, or different flows on a day they share.

The tracers of a river that is not there are a `fault` too, and so is a tracer the file does
not have; the other records are then judged. A mistake in the list fails the page.

What it cannot see:

- **Where a river's mouth was in the dataset.** The file holds only the cells it enters by.
- **Which stations make up an entry.** A river may have its flow from another one nearby.
- **A river's flow through the year.** Only its mean in the window is judged.
- **Other tracers.** Only the listed ones, `ALK` and `DIC` are read. A `rivers:` page in
  the same suite looks for values that are not finite in all of them.
- **A limit for a river that is not in the list.** Nothing judges it, and only the log says
  so. Keep the names in the two files the same.

### Expected flows from the dataset

A `discharge` holds for one window. For a file of another year, let the check work out what
each river was to have: give it the file of the river dataset that roms-tools read, and leave
`discharge` out of the list.

```yaml
      args:
        files: /project/input/rivers.nc
        grid: /project/input/grid.nc
        expected: /project/rivers.yaml
        stations: /project/data/river_dataset.nc
        start: "2013-01-01"
        end: "2014-01-01"
```

The expected flow of a river is then its **station total**: the mean over the window, in the
dataset, of the summed flow of all stations that belong to it. A station belongs to the
listed river nearest to its own position, if it is within that river's `within_km`, and
otherwise to none. A `discharge` that is in the list all the same is only repeated in the
message.

If some stations were scaled on purpose, with `station_adjustments` of roms-tools, write the
same factors into the list. With `coast_km`, the check also adds up all stations near the
coast:

```yaml
source: "positions from a map, factors as agreed for this model"
within_km: 60
coast_km: 50                    # may be left out
rivers:
  - {name: broad_river, lat: 1.50, lon: 10.60, within_km: 80}
  - {name: narrow_river, lat: 0.50, lon: 11.50}
factors:
  - {name: narrow_river, lat: 0.50, lon: 11.50, within_km: 20, factor: 0.5}
```

A factor applies to every station within its `within_km`, whichever river that belongs to,
before anything is added up. Write it from what was decided, not from the river file: the
check does not read the factors in the file, so that a wrong one shows in the ratio. A factor
with no station near it fails the page, and so does a station in two factors.

What changes in the records:

- `rivers.flow_ratio.<river>` is the file's flow over the station total. The message has both,
  the number of stations, and how many of them had a factor.
- `rivers.largest_cell_flow` is the largest flow into one cell when every listed river carries
  its station total.
- The message of `rivers.total_flow` has the station totals of the listed rivers together,
  and with `coast_km` the flow of all stations within that distance of the coast: of a land
  cell with a wet neighbor, by the grid's `mask_rho`. No limit judges either.
- The table has the station total of each cell's river, `station_total_m3s`.

**The file** has the names roms-tools reads: `FLOW` in m3/s over `time` and `station`,
`lat_mou`, `lon_mou`, and if it is there `ratio_m2s`, by which the flow is multiplied. Its
times must be dates and cover the window as those of the river file must. Its records in the
window all count the same, so begin and end a window on month borders if the dataset is
monthly. The file is read in parts, never whole.

**When it cannot say.** When the dataset's file is missing, damaged, lacks a variable, has no
dates (one of roms-tools' datasets counts its months as `201301`), does not cover the window,
has a station without a position, or a negative or infinite flow at a station of a listed
river, the ratios, `rivers.largest_cell_flow` and `rivers.total_flow` are `unevaluated` with
the cause `fault`.
The distances, the unlisted rivers and the tracers are still judged. A river that no station
belongs to, or whose stations have no flow in the window, has an `unevaluated` ratio, and so
is `rivers.largest_cell_flow` if the file has a cell for it. The same holds for a river with
a missing value at one of its stations: the river file has lost the same water, so the two
would agree. When only the flow near the coast is not known, only `rivers.total_flow` is
`unevaluated`; a missing value there counts as 0, and the message says so.

**What it cannot see: a wrong position in the list.** The stations and the cells are looked for
around the same point. If that is not where the river is, the check compares the small rivers
there with themselves, and they agree. Only `rivers.largest_unlisted_flow` can then find the
real one, if it is large enough. So check a new list once against flows of another origin: give
each river a `discharge` and leave `stations` out.

**Why a ratio is not exactly 1.** roms-tools leaves out stations far from the model's coast and
sets the smallest rivers to 0; the station total has them all. It also moves each station to
the coast, which can be tens of km away. Where that takes a small one into or out of a
river's distance, the ratio changes a little. Where it takes a **large** one over the border
between two listed rivers, or over the edge of a river's `within_km`, the ratios are far off
though the file is right: near 0 for one river, and many times 1 for the other. List the
neighbor too, or change the distance.

### Stations adjusted on purpose

roms-tools can scale the discharge of the stations near a position and set their alkalinity
and DIC (`station_adjustments` of its `RiverForcing`), and lists them in the file.
`ocean_metrics.river_checks:stations_adjusted` puts that list into the report:

```yaml
  - title: "Adjusted stations"
    check:
      call: "ocean_metrics.river_checks:stations_adjusted"
      args: {files: /project/input/rivers.nc}
```

The table has a row for each station. Three records, all `info`, give their number
(`rivers.adjusted_stations`) and their summed mean flow before and after
(`rivers.adjusted_flow_before`, `rivers.adjusted_flow_after`); they are 0 when nothing was
adjusted. Several files must have adjusted the same stations in the same way, or the records
are a `fault`. Each file has the mean flow over its own dates, and the table then has the mean
over all of them.

### The same water in two files

{func}`~ocean_metrics.river_checks.total_flow` says whether two river files carry the same
water, such as a new one beside the one a run before it used:

```yaml
limits: limits.yaml
pages:
  - title: "River water beside the earlier file"
    check:
      call: "ocean_metrics.river_checks:total_flow"
      args:
        files: /project/input/rivers.nc          # a path, a glob, or a list of them
        reference: /project/earlier/rivers.nc
        years: [2012, 2013]
```

```yaml
checks:
  river_total_flow.difference_pct:
    stop: {above: 1}
    basis: "made up: more than 1 % of the water gone or added"
```

For each year the flow of all entries is summed at each record and averaged over the
year's records. The record `river_total_flow.difference_pct`, with the year as `when`,
is the size of the difference in per cent of the reference's flow; its message gives
both flows in m3/s and the records and entries of each. The files may have different
entries and cover different periods. No grid is read, so water that moved to another
place is not seen. When two files of one side both have a record, it counts once, from
the file that starts first.

Could not evaluate, never a pass: a file that is missing, cannot be read or is on both
sides; a flow whose `units` say another unit than m3/s (without a label, or with one
that cannot be read, the numbers are taken as m3/s, as the model takes them); a year
that a file does not hold whole (no gap in it, and both ends covered, as for the rivers
that were meant), or whose record times differ between the two; a flow that is negative
or not finite; and a reference without flow.

## Did the run fail

{func}`~ocean_metrics.model_log.failure_lines` reads the log of a UCLA-ROMS or
roms-marbl-gpu run, started by C-Star or by hand, and says whether the run failed. Run it
on a log:

```bash
python -m ocean_metrics.model_log roms.out
```

It prints one line, the `health.failure_lines` record, and exits with a status a script
can act on:

| Exit status | Level | Meaning |
|---|---|---|
| 0 | `pass` | no line reports a failure, and the model reached the end of its time loop |
| 3 | `unevaluated` | cannot tell: the log is missing or empty, or it stops before the time loop ended |
| 4 | `stop` | at least one line reports a failure; the record counts them and quotes the first 5 |

Status 2 is a wrong command line. A script should continue on 0 and nothing else, and
only if the job itself also ended well: roms-marbl-gpu writes its last output after the
line that ends the time loop, so a log cut there passes, and a log cannot show a failure
that printed nothing. Read a log after its job has ended, one run per log.

A warning, such as one from MARBL, is not a failure here.

In a suite it is a `check:` page, judged by the shipped limit (`stop` above 0):

```yaml
pages:
  - title: "Did the run fail"
    check:
      call: "ocean_metrics.model_log:failure_lines"
      args:
        log: "{logs}/roms.out"
```

To count warnings or look for your own patterns, use `log_pattern`, next.

### A line that is known not to be a failure

A tool can print a line as an error and then carry on, which stops a healthy run. Name
that line in `not_counted`, with the reason: each key is a regular expression, matched
anywhere in a line and case-sensitively, and its value says why the line is no failure.

```yaml
      args:
        log: "{logs}/roms.out"
        not_counted:
          'Could not resolve 0123abc to a release tag': 'printed for every commit that is no release; the run carries on'
```

A failure line that a key matches is left out of the count and of the quotes. The record
says for each key how many lines it left out, 0 included, with the expression and the
reason; a line that several keys match goes to the first. Whether the time loop ended is
judged as before, on all lines.

Write the expression so narrowly that only the known line fits it: the whole line is left
out, with anything else that stands on it. In the example, the same message about another
commit still counts; with `[0-9a-f]+` for the commit it would not. An empty reason, an
expression that is not valid, and one that fits the plainest line of a kind of failure
(`ERROR`, `srun` and a blank do) are refused, but no check can tell that an expression is
narrow enough: read what the record says was left out.

In a suite, write a key in single quotes, in which YAML leaves a backslash alone. A key is
taken as written, braces too, but a reason is filled in like any other value, so a literal
brace there is `{{`. `python -m ocean_metrics.model_log` has no
such option.

## The positivity limiter's report

roms-marbl-gpu can limit tracer fluxes so that no cell goes below zero, and with
`posdef_report = .true.` it prints once a model day what the limiter did to each tracer.
{func}`~ocean_metrics.model_log.limiter_report` reads that report from the logs of a
run's segments and judges it by tracer and by day.

```yaml
limits: site-limits.yaml
pages:
  - title: "What the positivity limiter held back"
    check:
      call: "ocean_metrics.model_log:limiter_report"
      args:
        segments:
          - {log: /runs/first/roms.out, first_day: 2001-01-01, days: 31}
          - {log: /runs/second/roms.out, first_day: 2001-02-01, days: 28}
        tracers: [DIC, ALK]
```

Each segment names its log, the date of its first model day and the number of days the
log should hold; each segment begins the day after the one before ends.

| id | one for each | value |
|----|--------------|-------|
| `limiter.days` | segment | the days with a complete report |
| `limiter.cells` | tracer | the most limited cell-steps in one day, advection and lateral diffusion added |
| `limiter.min_factor` | tracer | the smallest factor a flux was multiplied by; 1 if nothing was limited |
| `limiter.withheld` | tracer | the amount held back, tracer unit times m3, added over the days (`info`) |

A table has each tracer's numbers for every complete day.

No limits ship. A limit is found by the record's id, so one entry judges every tracer
of the page. Name the ids as below, not `limiter.*`, which would also judge
`limiter.days` and `limiter.withheld`. The two shares are judged the same way, under
their own ids:

```yaml
checks:
  limiter.cells:
    report: {above: 1000}
    stop: {above: 100000}
    basis: "Made-up numbers: choose your own."
  limiter.min_factor:
    report: {below: 0.5}
    stop: {below: 0.01}
    basis: "Made-up numbers: choose your own."
  limiter.withheld_share:          # only with restarts
    report: {above: 1}
    basis: "Made-up numbers: choose your own."
  limiter.cells_share:             # only with restarts
    report: {above: 1}
    basis: "Made-up numbers: choose your own."
```

A missing day has no [`cause`](#levels-and-the-verdict) `fault`, so a C-Star
`ocean_metrics` step that should stop on it needs both `gate: true` and
`stop_on_unevaluated: true`.

The tracer records cover the complete days of all segments and say how many of how many
days that is, so a day beyond a `stop` limit still stops when another day is missing.
They are `unevaluated` when a segment has more reports than days or no day is complete,
and, with the cause `fault`, when a line of the tracer holds a number that cannot be read
(`****`, `NaN`) or no line of any log names the tracer. A missing or empty
log fails the page.

A day is complete when each header's total is the sum of its tracers' lines, and it has
the lateral-diffusion part if any day of its log has it. What this cannot see:

- **The date.** The report has none: the k-th report after the model's last start is the
  k-th day from `first_day`.
- **A log cut between the two parts of a day**, when no other day in that log has a
  lateral part, as in a segment of one day. The day reads as complete without it.

### As shares of what there is

Whether an amount is large depends on how much of the tracer there is. Name the catalog
source of the run's restarts, and two more kinds of records follow:

```yaml
      args:
        segments:
          - {log: /runs/first/roms.out, first_day: 2001-01-01, days: 31}
        tracers: [DIC, ALK]
        restarts: "run:restarts"
```

| id | one for each | value |
|----|--------------|-------|
| `limiter.withheld_share` | tracer with a line in a complete day, and each in `tracers` | the largest amount held back in one day, both paths added, in per cent of the tracer's amount in the domain at the last restart |
| `limiter.cells_share` | run, quantity `(all)` | the largest share, in per cent, of all cell-steps limited in one day |

The amount in the domain is the sum over wet cells of value times layer thickness (from
the restart's own `zeta`) times cell area, at the last record of the source, in the
source's order. The source holds the tracers, `zeta`, the grid (`h`, `pm`, `pn`,
`mask_rho`) and `sigma_w`/`Cs_w` (Vtransform 2 only), and only one tracer is read at a
time. In both shares the outermost row and column on each side of the grid do not count:
they hold the boundary values, which the model does not step and the limiter leaves alone.

`cells_share` divides the two headers' totals of a day by tracers x wet cells x layers x
the steps the header names. The tracers are those the log lists as the model starts
(`marbl_host: names = PO4 NO3 ...`).

The table gets a `withheld_share` column for the judged `tracers`, blank where it is not
known. A run that never limits a tracer gives it 0.

The shares cover the same complete days, and are `unevaluated` in the same cases as the
records above (no complete day, more reports than days). Also, with the cause `fault`:

- a `withheld_share` whose tracer the restarts do not hold, or has an amount that is not
  above 0 or a value in a wet cell that is not finite or is a fill, or whose amount held
  back cannot be read on some day; every one of them when `zeta` is so;
- `cells_share` without the list of tracers in a log that has reports, with copies of the
  list that differ, or with a report line that names a tracer not in it;
- all of them when the restarts are missing, empty or cannot be read, have no usable grid,
  or are not in any catalog. The records above are still judged.

## Counting log lines

{func}`~ocean_metrics.run_health.log_pattern` counts the lines of a run's log that
match any of `patterns` and none of `exclude` (case-insensitive regular expressions),
and returns one `health.log_pattern` record whose value is the count and whose message
quotes up to 5 of them. The log is read as bytes, split on newlines only (a bare
carriage return, as a progress bar writes, does not end a line) and decoded as UTF-8
with undecodable bytes replaced. It matches `grep -i -E "<patterns joined by |>" LOG | grep -v -i
-E "<exclude>" | wc -l`, apart from Python's regular expressions. A missing or empty log
raises, so the page is `unevaluated`. The limit comes from your limits file.

```yaml
pages:
  - title: "Errors in the log"
    check:
      call: "ocean_metrics.run_health:log_pattern"
      args:
        log: "{logs}/roms.out"
        patterns: ["error", "blow.?up"]
        exclude: ["no error"]
```

## Limits

Every number a check judges is judged against a limit read from a YAML file, never one
written in the code. ocean-metrics ships its defaults
([`limits.yaml`](https://github.com/CWorthy-ocean/ocean-metrics/blob/main/ocean_metrics/limits.yaml));
a suite's `limits:` key names your site's file, whose entries replace the defaults of
the same name. The path is absolute or relative to the suite file.

A limits file has three sections:

| Section | Keyed by | Judges |
|---|---|---|
| `ranges` | variable of model output and input files (`temp`, `salt`, `NO3`); `pH` for every pH variable, `*` for any other | the value of every ocean cell |
| `rivers` | tracer of the river forcing; `*` for any other | the values river water carries |
| `checks` | check `id` (`health.nonfinite`, `halifax.cfl_hotspots`), or the start of ids followed by `.*` | the `value` of a check's record |

Each entry has `info`, `report` and `stop` rules (one rule, or a list) and a `basis`,
the reason for its numbers, which every record judged by it carries. A rule says
which values are outside it: `below`, `above`, or both. The level is the most severe one
whose rule is broken.

In `ranges`, a rule is applied to every ocean cell. Two more keys say how:

- `share_pct`: how much of the cells (percent) may be outside at a step before the rule applies. The defaults report a range broken in more than 0.1% of the cells, so a tracer that dips just below zero in a few cells is not reported. Without it, one cell is enough.
- `where`: which cells the rule counts, by the depth of the bottom: `bottom_deeper_than` or `bottom_shallower_than`, in meters.

An entry, beside its rules, may give `missing_value`: a value the model writes where it
does not compute. The shipped `pH` entry has `missing_value: 0`, since MARBL writes pH 0
where it does not run. Cells holding that value are left out of the range counts and the
statistics, and are not taken for NaN. Where they are, decides what is said:

- On the domain's edge ring, where ucla-roms never runs MARBL: nothing; it is expected.
- Off the ring, in a field computed elsewhere (a tile, or a whole restart, MARBL did not
  run): `health.not_computed` (`inputs.not_computed` for an input file), `report` by
  default; its value is the percent of the ocean cells off the ring holding it.
- In every ocean cell of every restart (the abiotic carbonate system switched off):
  `health.never_computed`, `info` by default, in place of the range, copy, all-zero and
  repeat checks; the field still gets `health.nonfinite`. A field that should have been
  computed but never was reads the same: look at the record if MARBL was on.

Telling land from cells left out takes the grid's land mask: an input file scanned
without one has its `inputs.not_computed` record `unevaluated`.

A site file's own `pH` entry replaces the shipped one whole, `missing_value` included:
copy `missing_value: 0` into it, or MARBL's edge ring is reported out of range.

The shipped `*` entry treats a variable as a concentration: it reports one below zero.
A signed variable (a velocity, a flux, a difference) needs an entry of its own, or it
is reported as negative. The shipped file has entries for the signed variables of
ucla-roms' restarts, averages, CDR and surface-flux output, MARBL's diagnostics and
tidal files. It has none for the budget terms of ucla-roms' diagnostics output
(`u_adv`, `temp_advx`, `DIC_mixz`, ...): a page that reads that file needs a site
entry for each. A `negative` problem on a variable that is not a concentration means an entry
is missing.

Halifax's rule (D41), "temperature below -2 °C stops the run, except in cells shallower
than 20 m, where it is reported unless below -3 °C":

```yaml
ranges:
  temp:
    report: {below: -2.0, above: 25.0}
    stop:
      - {below: -2.0, where: {bottom_deeper_than: 20}}
      - {below: -3.0}
      - {above: 25.0}
    basis: "D41: shelf water near freezing; daily means in shallow cells may dip below -2 C."
```

A cell at -2.1 °C over 25 m of water stops; the same over 15 m is reported; -3.1 °C
stops anywhere.

From Python, pass limits to a check with `limits=`:

```python
import ocean_metrics as om
from ocean_metrics import limits

site = limits.load("halifax-limits.yaml")   # the defaults, with this file over them
h = om.health("my_run", limits=site)
```

A run copies the limits in force into its report folder as `limits.yaml`, and
`manifest.json` and `checks.json` record the site file and the sha256 of it and of the
shipped defaults, so a verdict can always be traced to the numbers that gave it.

**Changing a limit.** The scans' cached counts are keyed by the rules they counted
against: a range rule's bounds and `where` (and the bottom depth, for a rule with a
`where`). A change to those recounts on the next run: for model output every variable of
every restart scanned, since a restart is cached whole, so on a large run it costs the
first scan's time again; for input files only the variables it covers. A changed
`share_pct`, basis or `checks:` entry only rejudges the counts already made. That is the
way back after a `stop`: change the limit (with its basis), and run the check again.

**One limit for many ids.** A `checks:` entry whose name ends in `.*` judges every id
that starts with what is before the star, unless the id has an entry of its own. Of
several that fit, the longest wins. The record's `limit` names the entry that judged it.

```yaml
checks:
  low_salinity.surface.*:          # every point
    report: {below: 10}
    basis: "made-up default"
  low_salinity.surface.mouth_a:    # but this one
    report: {below: 2}
    basis: "made-up exception"
```

An entry of the exact id wins over any pattern, also a shipped one over a pattern of
your site file. A pattern judges every record with a value under it, whatever level the
check gave it, so make it no broader than the records it is meant for. It never judges
the ids that no `checks:` entry may (`health.range`, a `*.page`).

**Mistakes in a site file.** A rule with a bound that is not a finite number, a
`share_pct` outside 0 to 100, a `ranges:` entry named with a boundary side (`temp_south`:
the side is dropped before a lookup, so name it `temp`), a `checks:` entry for a check
judged by its ranges (`health.range`), a `checks:` name with a star anywhere but in a
final `.*`, a `health.step` entry with no `above:`, and a
`missing_value` that is not a finite number, or is given on `*` or outside `ranges:`,
are refused when the file loads, as is a `share_pct` of 100 or more. A name that nothing in
the run looks up (a misspelled variable or check id, or an entry for another suite's
pages) cannot be told from a project's own, so a run lists, in its log, every entry of
the site file that judged nothing in it. A `where:` rule that counts no cell (no water
that deep) does not apply.
