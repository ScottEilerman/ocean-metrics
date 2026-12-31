# Efficiency of a CDR-Lite run

A CDR-Lite run of UCLA-ROMS or roms-marbl-gpu carries each carbon dioxide removal (CDR)
release as passive tracers: an alkalinity and a DIC tracer for an ocean alkalinity
enhancement (OAE) release, one DIC tracer for a direct ocean removal (DOR) release. One
command turns its `_cdrtrc` output into a table of every release's CDR efficiency against
time since it began:

```bash
python -m ocean_metrics.cdr_lite output/ --grid grid.nc --forcing cdr_forcing.nc --output tables/run1
```

It writes `tables/run1.nc` and `tables/run1.csv`, prints a line per release, and exits
with 0, or with 3 if any release could not be evaluated (the line says why). An earlier
table of that name is removed first. From Python:

```python
from ocean_metrics.cdr_lite import release_efficiency

table = release_efficiency("output/", "grid.nc", "cdr_forcing.nc")
table.isel(release=0).plot.scatter(x="days_since_start", y="efficiency")
```

## What to give it

- **The output**: files, folders or glob patterns, all from one run. For a chain of
  segments, give every segment's folder. The output must be *averaged*
  (`wrt_cdr_lite_avg`) and hold the gas exchange (`wrt_gas_exchange`). With
  `wrt_vertical_integrals` the table also says what is still in the domain. The 3-D
  fields (`wrt_tracers`, `wrt_sources`, `wrt_thickness_weighted`) are not read.
  roms-marbl-gpu stops above 256 fields in a record. The two switches take 3 for an OAE
  release and 2 for a DOR release, so about 80 OAE or 120 DOR releases fit in a run.
- **The grid file** the run used, whole, for the cell areas and the land mask.
- **The CDR forcing file** the run used, with releases given as tracer fluxes at points
  (not as volumes of water). It is read as [the release table
  check](checks.md#a-release-forcing-file-against-its-table) reads it, as the model
  does: `cdr_time` in days, the tracers in the model's order, each release's position,
  depth, `hsc` and `vsc`. It must count from the date the output's `ocean_time` counts
  from, the run's reference date. The amount added is read from it, not from the
  model's source fields, which a large run switches off. It is also not read from the
  list of releases the file was made from: the model applies what the file says.
- `--time-interpolation` (`time_interpolation=True`) if the run set
  `cdr_time_interpolation`. No file records this, so the table can only be as right as
  this answer. By default each forcing record holds until the next.
- `--time-step` (`time_step`), the model's time step in seconds, or more: 3600 unless you
  give it. It serves only to tell a record that was [never written](#no-trace) from a
  release that began too late in a window to be in it. Give it if your step is longer,
  and give your own step if your output windows are no longer than this (hourly
  averages): otherwise a release's first record is not judged that way.

The run must start before a release does, and its output must have no gap from then on.

## Definitions

For each release, up to the end of each output window:

- **Uptake** is the air-sea CO2 flux anomaly (`FG_CDR_*`, positive into the ocean) over
  the ocean cells inside the grid's outermost ring, summed over the windows. The ring
  holds the boundary condition and is not part of the model's budget.
- **Amount added** is the alkalinity added plus the DIC removed. For OAE that is the
  alkalinity and for DOR the DIC removed. For a release that does both, the two add up;
  DIC that a release *adds* counts against it, as in roms-tools.
- **Efficiency** is uptake divided by the amount added *so far*, so it can fall while a
  release is on.

## The table

Dimensions `release` and `time`; the CSV has one row for each pair, with the same names.

| Name | Unit | What it holds |
|---|---|---|
| `release` | | the release's name in the forcing file |
| `kind` | | `oae`, `dor`, or `mixed` (alkalinity and DIC) |
| `tracers` | | the tracers that carry it, `CDR_OAE_ALK1 CDR_OAE_DIC1` |
| `lon`, `lat`, `depth` | °, °, m | where it is released |
| `release_start`, `release_end` | | when its rate leaves 0 and returns to it; no end if it is on at the forcing's last record |
| `window_begin`, `time` | | the output window; `time` is its end |
| `days_since_start` | days | `time` minus `release_start`; negative before the release |
| `co2_uptake` | mol | cumulative extra CO2 uptake |
| `alkalinity_added` | mol | cumulative alkalinity added (equivalents) |
| `dic_removed` | mol | cumulative DIC removed; negative if DIC is added |
| `amount_added` | mol | the sum of the two |
| `efficiency` | 1 | `co2_uptake / amount_added`; empty before the release begins |
| `alkalinity_in_domain`, `dic_in_domain` | mol | the anomalies in the domain, a mean over the window |
| `alkalinity_left`, `dic_left` | mol | what left the domain, a mean over the window: a **residual** |
| `share_left` | 1 | the share that left of the alkalinity added, or for DOR of the DIC removed: a **residual** |
| `problem` | | why the release could not be evaluated, and from when; empty if it was |

A number that cannot be had is NaN (empty in the CSV).

### What left the domain is a residual

`_cdrtrc` files hold no boundary flux. What left is what the budget lacks:

- alkalinity left = added − in the domain
- DIC left = uptake − DIC removed − in the domain

So the budget closes by construction, and that says nothing about whether it is right:
the residual holds every error of the other terms, such as a wrong forcing file or a flux
written in single precision. The test is that it stays near 0 until the plume can have
reached a boundary. Expect a small error at the start: the model averages the state at
the end of each step, so `alkalinity_in_domain` is ahead of the amount added by half a
time step's release. In the first window of a release that is up to
`time step / window length` of the amount, and it fades after that. `dic_left`, and
`share_left` for DOR, also take the CO2 flux as steady within a window. In a synthetic test
with a fast-changing flux, that put `share_left` off by 0.047 in the first window with
30-day windows, and by 0.002 with daily ones.

The model can measure the export: `do_upscale` writes each tracer's flux through the open
boundaries to `_uscl` files. The table does not read them;
[the budget check](#budget) does.

## A worked example

Two releases over 9 km² of ocean, in three output windows that end on days 1, 3 and 4. An
OAE release adds 1 mol of alkalinity a second from day 0.5 to day 2. A DOR release
removes 0.5 mol of DIC a second from day 2 to day 4. The flux is the same in every cell,
but in the second window of the OAE release, where it is 0 outside 4 km²:

| Window (days) | OAE flux (mmol/m²/s) | DOR flux (mmol/m²/s) |
|---|---|---|
| 0 to 1 | 1 × 10⁻⁶ | 0 |
| 1 to 3 | 2 × 10⁻⁶ over 4 km² | 4 × 10⁻⁶ |
| 3 to 4 | 1 × 10⁻⁵ | 1 × 10⁻⁵ |

Uptake is flux × area × time, and a day has 86,400 s:

| Up to day | OAE uptake (mol) | Added (mol) | Efficiency |
|---|---|---|---|
| 1 | 10⁻⁹ × 9×10⁶ × 86,400 = **777.6** | 0.5 d × 1 mol/s = 43,200 | 0.018 |
| 3 | 777.6 + 2×10⁻⁹ × 4×10⁶ × 172,800 = **2,160** | 1.5 d × 1 mol/s = 129,600 | 0.0167 |
| 4 | 2,160 + 10⁻⁸ × 9×10⁶ × 86,400 = **9,936** | 129,600 | 0.0767 |

| Up to day | DOR uptake (mol) | Removed (mol) | Efficiency |
|---|---|---|---|
| 3 | 4×10⁻⁹ × 9×10⁶ × 172,800 = **6,220.8** | 1 d × 0.5 mol/s = 43,200 | 0.144 |
| 4 | 6,220.8 + 10⁻⁸ × 9×10⁶ × 86,400 = **13,996.8** | 86,400 | 0.162 |

In the last window the depth integral of the OAE alkalinity is 10.8 mmol/m², which is
97,200 mol over 9 km². All 129,600 mol were in by then, so 32,400 mol, a share of 0.25,
have left. `tests/test_cdr_lite.py` holds the tool to these numbers.

## In a suite or a C-Star workplan

{func}`~ocean_metrics.cdr_lite.efficiency` writes the table from a [`check:`
page](checks.md), and {func}`~ocean_metrics.cdr_lite.output_files` checks the files first:

```yaml
name: cdr-lite
limits: /work/inputs/limits-cdr-lite.yaml   # your copy of the example
pages:
  - title: "Output files"
    check:
      call: "ocean_metrics.cdr_lite:output_files"
      args: {files: ["{run}"], grid: "{grid}", stream: cdrtrc, start: 2012-01-01, end: 2013-01-01}
  - title: "Efficiency"
    check:
      call: "ocean_metrics.cdr_lite:efficiency"
      args: {files: ["{run}"], grid: "{grid}", forcing: "{forcing}", output: "{tables}/efficiency"}
```

The names in braces come from the suite's `defaults:`, or in C-Star from the step's
`context:`. `output` must be an absolute path. A step can name its own output folder:

```yaml
- name: efficiency
  application: ocean_metrics
  blueprint: inline
  depends_on: [lite]
  blueprint_overrides:
    suite_file: {location: /work/suites/cdr-lite.yaml}
    gate: true
    stop_on_unevaluated: true
    context:
      run: {location: "{{output_dir: lite}}"}
      grid: {location: /work/inputs/grid.nc}
      forcing: {location: /work/inputs/cdr_forcing.nc}
      tables: {location: "{{output_dir: efficiency}}"}
```

For a chain, give each segment a name in `context:` and list them all in `files:`.

`efficiency` returns one `cdr.efficiency` record per release:

- Its value is the efficiency at the end of the output, at level `info`. A `checks:` entry
  in your [limits file](checks.md#limits) can judge it.
- A release that has not begun by then is `info`, with no value.
- One that could not be evaluated is `unevaluated`, never a pass, and the table keeps what
  was known up to then. A depth integral that is not finite, or was not written, makes a
  release `unevaluated` too, though its efficiency stands in the table.

Its [`cause`](checks.md#levels-and-the-verdict) is `fault` when a file is missing,
damaged or not whole, or does not fit the run: a gap in the output, a release that began
before the output did, a missing `FG_CDR_*` field, a flux or a release rate that is not
finite, a record that was not written, and a flux before the release starts or an output
tracer that the forcing releases nothing into (the forcing file is not the one the run
used). One cell that is not finite is enough here, since the sum over the domain is then
not to be had; other checks give no cause for a single cell. It has no cause where the
files are sound and there is still no number:

- two releases share a tracer, or several release points feed one and the forcing has no
  `release_name`;
- the forcing releases nothing into a release's tracers, and the output has nothing of
  them;
- the amounts it added and removed add up to 0;
- its flux is exactly 0 everywhere in every window since it began, beside a depth
  integral that is not: the tracer exchanged no gas. Without such an integral nothing
  tells this from an empty record, and the cause is `fault`.

When nothing could be evaluated (no files, snapshots, a forcing that does not cover the
output or that repeats in a cycle), there is one `unevaluated` record with the cause
`fault`, and no table. An earlier table at `output` is removed first, so an old one is never taken for the new
result. A file there that is not such a table is left alone.

(no-trace)=
### A record that was never written

A job that is killed while it writes leaves zeros behind, and a zero flux would read as an
efficiency of 0. A release is `unevaluated` from a record on in which

- a total that was not 0 before is exactly 0 again,
- its flux and depth integrals are all exactly 0, though the forcing had added to it by
  `time_step` before the window ends (by its start, for a shorter window). A release that
  has only begun below the surface has a flux of 0 and a depth integral that is not, and
  one whose rates add up to 0 again is not judged by its zeros. One whose tracers had all
  left the domain, so wholly that every total is exactly 0, would be reported too; or
- the release adds alkalinity only, DIC is in the domain (more than 10⁻⁹ of the
  alkalinity added), and its flux has been exactly 0 in every window so far.

Some cannot be told, in a release's first windows: a flux that was not written, when the
output has no depth integrals, for a DOR release, or when the DIC integral was not
written either (it looks like a release still below the surface); and a record of zeros
where the alkalinity is not written (`wrt_alk = .false.`) or there are no depth
integrals. The uptake is a sum, so every later number is then too low, not only that
window's. A run should write both depth integrals, of alkalinity and of DIC.

### What gives a wrong efficiency without a sign

The table takes your word for the run's inputs. These give a number at level `info`:

- a forcing file with the right releases and another amount, or with a start later than
  the run's while the flux is still 0;
- a grid of the right shape with other cells or another mask;
- a record of which one part, a tile of the model, was not written and is 0.

A run with `do_upscale` can be held to [a budget that must close](#budget), which finds a
wrong amount and a wrong grid without that condition. Without it, look for them in the
residual, which needs both depth integrals in the output. For a
release whose plume cannot have reached a boundary, a wrong amount or a wrong grid puts
`share_left` far from 0. A part that is missing from the flux alone leaves an OAE
release's `share_left` at 0, and shows in `dic_left`; one that is missing from every
field shows in `share_left` in that window only.

## Are the output files healthy

{func}`~ocean_metrics.cdr_lite.output_files` reads every record of every field of a run's
`_cdrtrc` or `_cdrgas` files (`stream: cdrgas`, from the run that made the carbonate
sensitivities). No limits ship for these records: without a limit each is `unevaluated`.
[`examples/limits-cdr-lite.yaml`](https://github.com/CWorthy-ocean/ocean-metrics/blob/main/examples/limits-cdr-lite.yaml)
has these:

| Record | Value | Example limit |
|---|---|---|
| `cdr_files.missing` | fields that one file has and another lacks, or a `_cdrgas` file without `ddic_dco2` or `ddic_dalk` | `stop` above 0 |
| `cdr_files.nonfinite` | ocean cells that are NaN, Inf or a fill, in the worst record of a field | `stop` above 0 |
| `cdr_files.unwritten` | fields that are exactly 0 in every ocean cell of a record and were not before, as when a job is killed while it writes; not looked for in `*_source` fields | `stop` above 0 |
| `cdr_files.gaps` | gaps and overlaps between records; for snapshots, a step longer than 1.5 times the usual one is a gap | `stop` above 0 |
| `cdr_files.coverage` | days of `start` to `end` missing at the two ends; `unevaluated` without both dates. The first `_cdrtrc` snapshot may be one step after `start`; the last must be at `end`; a single one is `unevaluated` | `stop` above 0 |
| `cdr_files.failed_solve` | `_cdrgas` only: percent of ocean cells with no sensitivity in the worst record, where a CDR-Lite run would exchange no gas | `report` above 0 |

If the files are not there or cannot be read, there is one `unevaluated`
`cdr_files.missing` record, with the cause `fault`. `cdr_files.gaps` and
`cdr_files.coverage` are `unevaluated` with no cause where the files are sound and cannot
say: fewer than three snapshots, a single snapshot, or no `start` and `end`.

A chain of snapshot segments that each end in a short step (10-day output in 12-day
segments) is reported as having gaps by `cdr_files.gaps`, though nothing is missing.
Averaged output is not affected.

(budget)=
## Does the budget close

{func}`~ocean_metrics.cdr_lite_budget.closure` holds each tracer of a run to its budget,
with every term measured:

```yaml
  - title: "Budget"
    check:
      call: "ocean_metrics.cdr_lite_budget:closure"
      args:
        files: ["{run}"]
        grid: "{grid}"
        forcing: "{forcing}"
        start: 2012-01-01       # when the budget begins
        time_step: 360          # the model's, in seconds
        end: 2012-02-01         # what the run must have reached
```

**Give `end` wherever the check gates a step.** Without it, a `start` at or after the last
restart is `not_due`, which stops nothing, so a step pointed at another segment's folder
passes. With it, a last restart that is not at `end` is `unevaluated` with the cause
`fault`, and nothing of the budget is `not_due`.

Check a segment after it has ended: while it runs, its windows pass its last restart, and
that is a fault. A segment that was killed after a restart and continued in another folder
overlaps its continuation: give its files up to that restart only.

```python
from ocean_metrics.cdr_lite_budget import closure

result = closure(["output/"], "grid.nc", "cdr_forcing.nc", "2012-01-01", 360)
result.table   # every term in mol, a row per tracer and restart time
```

It is what the efficiency cannot tell you: a release file with another amount, or a grid
of the right shape with other cells, gives an efficiency without any sign, and a budget
that does not close.

For every tracer and every restart time after `start`, in mol:

```
miss = added + from the air - (in the domain - in the domain at start) - exported
```

| Term | From |
|---|---|
| added | the forcing file, by the record that each model step takes. Negative for a DOR tracer; none for the DIC tracer of an OAE release |
| from the air | `FG_<DIC tracer>` in `_cdrtrc`, times the window's length and each cell's area (DIC tracers only) |
| in the domain | the tracer in the restart, times the layer thickness (with that restart's `zeta`) and area, over the ocean inside the outer ring |
| exported | `<tracer>_add_<side>` in `_uscl`, times the window's length, over the sides the files have; positive out of the domain |

The run needs `do_upscale` and `wrt_gas_exchange`, averaged `_cdrtrc` output, and a
forcing whose records each hold until the next (`cdr_time_interpolation = .false.`, the
default). `_cdrtrc` and `_uscl` windows must run from `start` to each restart time without
a gap or an overlap, so make `start` and the restarts window edges. The grid file gives
`h`, `sigma_w`, `Cs_w` and `hc`. `files` may name the output of one segment or of a whole
chain.

**Where the budget begins.** A restart record at exactly `start` gives what the domain
held then: to check one segment, give its folder and the restart it began from. Without
such a record, or without the tracer in it, a release that the forcing has added nothing
to before `start` is taken to have held nothing, and the message says so. One it has added
to cannot be judged. Of two restart records of one time, the first from a whole file is
read.

**What one segment tells.** The miss is divided by all that was added to the release, so a
segment checked alone after a release has ended says nothing about its amount: twice the
dose can miss by 10⁻⁸ there. The amount is tested by the segment in which it is released,
or by the whole chain from the first `start`. Each segment's miss and exported share stand
alone and do not add up to the chain's.

| Record | Value |
|---|---|
| `cdr_lite.closure` | the size of `miss` over the amount added to the release from the forcing's beginning to then (by its alkalinity, for an OAE release's DIC tracer; before anything is added, over all the file will give) |
| `cdr_lite.exported_share` | what left over the same amount |

(wrong-sign)=
**The part with the wrong sign.** An advection scheme without a limiter leaves values of
the wrong sign beside sharp fronts. `wrong_sign: true` among the `args` reports how much of
each release's own tracer (`CDR_OAE_ALK…`, `CDR_DOR_DIC…`) that is, at every restart time:

| Record | Value |
|---|---|
| `cdr_lite.wrong_sign.<release>` | what lies in cells of the sign opposite to that of the amount added, over the amount added from the forcing's beginning to then |
| `cdr_lite.wrong_sign_surface.<release>` | in the top layer alone, what lies in such cells over what lies in the others |

The cells and volumes are those of *in the domain* above, so what has left is in neither.
The budget holds both signs, so it closes with or without such a part. The amount is what
the forcing adds from its beginning, also where the budget begins later: a model that did
not take all of it has less. A record is `unevaluated`:

- `not_due` for a release that nothing is added to yet, with `end` too;
- with the cause `fault` when the restart cannot give the tracer, as below;
- without a cause for a release that the forcing never adds to, and the second also where the
  top layer holds nothing of the amount's sign, as under a release at depth. A step that
  stops on `unevaluated` stops on these.

When nothing at all can be judged the two records are absent, and the `(all)` record says
why.

The quantity is the tracer. No record has a level until your
[limits file](checks.md#limits) gives one; these numbers only show the form:

```yaml
checks:
  cdr_lite.closure:
    report: {above: 0.01}
    stop: {above: 0.05}
    basis: "Your own: what a budget that closes may miss."
  cdr_lite.exported_share:
    report: {above: 0.1}
    basis: "Your own: what share may leave before the domain is too small."
  cdr_lite.wrong_sign.*:            # these two with wrong_sign: true
    report: {above: 0.1}
    basis: "Your own: what the scheme may leave of the wrong sign."
  cdr_lite.wrong_sign_surface.*:
    report: {above: 0.05}
    basis: "Your own: the same at the surface, where the tracer exchanges gas."
```

A tracer is `unevaluated`, with the cause `fault`, never a pass, when:

- it has no `_uscl` output: what left is then only a residual. The message gives it in mol
  and as a share of the amount, and claims no closure;
- a window that it needs is missing or given twice, or a restart is damaged or short;
- a side that the file has `h_<side>` for is missing for it, or the file has fluxes of a
  side without its `h_<side>`;
- a value is not finite in an ocean cell or on a boundary;
- the forcing has it and the output has not, or the other way round;
- a record was never written: a `_cdrtrc` total that was not 0 is exactly 0 again; an
  `h_<side>` of a `_uscl` record has a value that is not finite, or none above 0; a
  restart tracer is 0 everywhere though its release has been added to for longer than a
  time step; or the DIC tracer of an alkalinity pair is 0 everywhere in a restart after
  gas was exchanged;
- a restart file does not hold two records one `time_step` apart;
- the forcing adds nothing to its release (no cause where the output has nothing of it
  either).

What goes wrong in one window leaves the restarts before it judged.

The quantity `(all)` is the run as a whole, and its record, also `unevaluated` with the
cause `fault`, says:

- which file cannot be used (no records, damaged, another domain): it is left out, and the
  others are judged as far as they reach;
- that `_cdrtrc` or `_uscl` windows run past the last restart: a restart is missing, or
  the run is still going on or ended between two restarts;
- that the last restart is not at `end`;
- which `_uscl` file lacks a side that others have: the files of one run do not differ
  in their open sides.

When nothing can be judged (no restart, a forcing that does not cover the run or repeats
in a cycle), it is the only record of each kind. A `start` at or after the last restart is
`not_due` when there is no `end` and nothing above to say.

A `_cdrtrc` record of zeros is not seen when nothing earlier in `files` shows that it
should not be, as in the first window of a segment checked alone: its flux then counts as
0. `_uscl` records are told by their `h_<side>`. A side that some `_uscl` files have and
others lack is reported; if EVERY `_uscl` file given lacks the same side, nothing says so
and only the miss shows it.

(explicit)=
## Against an explicit release

A run with MARBL can carry one *explicit* release: it adds to the model's own `ALK` or
`DIC`, and the twins `ALK_ALT_CO2` and `DIC_ALT_CO2` go on without it.
`FG_CO2 - FG_ALT_CO2` is then the CO2 flux that the release caused. The same run may carry
the CDR-Lite pair of the same release, in the same release file, so that the two
efficiencies can be laid side by side.

### The explicit efficiency

{func}`~ocean_metrics.efficiency_checks.explicit_efficiency` writes the [table](#the-table)
of the explicit release, with the same columns, units and cells, and reports
`cdr.explicit_efficiency`, its value at the end of the output:

```yaml
  - title: "Explicit efficiency"
    check:
      call: "ocean_metrics.efficiency_checks:explicit_efficiency"
      args:
        files: ["{run}"]
        grid: "{grid}"
        forcing: "{forcing}"
        output: "{tables}/explicit"
        stream: bgc_dia_avg    # or cdr: whichever holds FG_CO2 and FG_ALT_CO2
```

- **The release** is what the release file adds to `ALK` and `DIC`. The points of CDR-Lite
  tracers in the same file are left alone. Amount added, `kind` and `release_start` are
  those of the table above; `release` is the points' `release_name`.
- **Uptake**, by default (`way: flux`), is `(FG_CO2 - FG_ALT_CO2)` times area times window
  length, summed over the ocean cells inside the outer ring from the start of the release;
  [the other way](#by-inventory) takes it from the restarts. For the flux, the output must be
  averaged. The model writes both fluxes in mmol/m²/s, positive into the ocean, in either
  stream; a file with another unit, or none, is refused.
- What this way does not give (what is in the domain, what left it) is empty. The file's
  `way`, `stream` and `files` attributes and every message say how the table was made.

There is no efficiency, and the record is `unevaluated`, when nothing goes into `ALK` or
`DIC`, when releases of two names do (their fluxes cannot be told apart), when the rates
of one release's points add up to 0 at every time, or when something goes into a twin.

It is `unevaluated` with the cause `fault`, never a pass, when a file is missing, damaged
or empty; when from the start of the release on there is a gap, a flux that is not finite
or is a fill in a wet cell, a record in which `FG_CO2` or `FG_ALT_CO2` is 0 everywhere
(not written), or a window that begins after the release did with the two equal in every
cell (the release is not in this run); or when the two differ before the release begins
(another release is in this run, or the twins did not start equal). Two limits of this:

- A run that starts with the release has no window before it, so another release that is
  on from the start cannot be seen.
- A deep release can leave the surface fluxes exactly equal until its plume is there, and
  is then reported as not in the run.

(by-inventory)=
### By inventory

`way: inventory` needs no flux. It takes the uptake from what the run holds, at every
restart time after the start of the release:

```
uptake = (DIC - DIC_ALT_CO2 in the domain) + what left - the DIC the release added
```

```yaml
      args:
        files: ["{run}"]       # the restarts and the _uscl files
        grid: "{grid}"         # with h, sigma_w, Cs_w and hc
        forcing: "{forcing}"
        output: "{tables}/explicit_inventory"
        way: inventory
        time_step: 360         # the model's, in seconds
```

- The domain is the ocean inside the outer ring, by volume, with each restart's own
  `zeta`, as in [the budget](#budget). Only `DIC` and `DIC_ALT_CO2` are read.
- **What left** is `DIC_add_<side>` of the `_uscl` files (`do_upscale`), which the model
  writes as `DIC` less its twin, from the start of the release to the restart. Without
  `_uscl` files it is not counted, and the table, the message and the file's attributes
  say so. Files that are there but incomplete are a fault: a side that only some of them
  lack is one. A side that EVERY `_uscl` file lacks says nothing, and reads as closed.
- **The twins must be equal when the release begins**, or it cannot be told apart. The
  last restart record at or before its start, among `files`, is read for that: if `DIC`
  or `ALK` differs from its twin in any ocean cell there, that is a fault. Without such a
  restart they are taken to have been equal, and the message and the `twins_at_start`
  attribute say so.
- A release that has not begun by the last restart has an `info` record and no
  efficiency.
- The rows are the restart times, so `window_begin` is empty. `dic_in_domain` is at that
  time and `dic_left` is the measured export since the start: neither is a window mean or
  a residual. Compare such a table with [`every_month: false`](#difference) unless the run
  wrote a restart at every month's end.
- The DIC added is counted by the forcing record that each model step takes, so a release
  that adds DIC cannot be judged this way with `cdr_time_interpolation`.

It is also `unevaluated`, with the cause `fault`, when there is no restart, or none after
the release's start though the `_uscl` files go on past it; when two restart files hold
the same time; when a restart that is read lacks `DIC` or `DIC_ALT_CO2`, holds a value
that is not finite in a wet cell, was not written, does not have two records one
`time_step` apart, or has the two equal in every cell after the release began; and when a
`_uscl` window is missing, unwritten or lacks a side.

The two ways can part for a reason in the model. MARBL gives the twin a burial of calcium
carbonate of its own at the sea floor, by the saturation there
(`P_CaCO3_ALT_CO2%sed_loss`). A release that reaches the sea floor near the saturation
depth changes what the domain holds without any flux, and only the inventory has it.

(difference)=
### The difference between two curves

{func}`~ocean_metrics.efficiency_checks.difference` compares two tables, of
{func}`~ocean_metrics.cdr_lite.efficiency` or of the explicit release, at the ends of the
months:

```yaml
  - title: "Tracers against the explicit release"
    check:
      call: "ocean_metrics.efficiency_checks:difference"
      args:
        table: "{tables}/efficiency.nc"
        reference: "{tables}/explicit.nc"
        name: tracers
        release: alkaline      # only if the table has more than one
        first_month: 2
        min_months: 6
```

Month 1 is the calendar month in which the release begins, and its end is the first
instant of the next month. The rows read are those at a month's end, from `first_month` to
the last one that both tables reach. **`min_months` is the number that this last month
must have**, counted from the month of the release, not how many are compared: with the
values above, the ends of months 2 to 6 are enough. Neither has a default.

The record is `cdr.efficiency_difference.<name>`, the largest
`abs(table - reference)` over those months. Its message gives the month, both values, the
signed difference, how far it read and what each table is (CDR-Lite, or explicit by which
way); the report's CSV has a row per month. It has no
level until your [limits file](checks.md#limits) gives its id one, so each comparison is
judged by its own entry. These numbers only show the form:

```yaml
checks:
  cdr.efficiency_difference.tracers:
    stop: {above: 0.05}
    basis: "Your own: how far the tracers may be from the explicit release."
  cdr.explicit_efficiency:
    report: {above: 1.0}
    basis: "Your own: what efficiency is worth a look."
```

It is `unevaluated`, never a pass:

- with the cause `fault`, when `table` and `reference` are one release of one file, a
  table is missing or damaged, its release has a problem, a month end is lacking or has no
  number, or the two are not the same release (`kind`, `release_start`, `release_end`,
  `lon` and `lat` to 0.01 degree, `depth` to 0.01 m; a release of several points has no
  place, so it cannot be shown to be the same). The amounts may differ: a
  tracer's efficiency does not depend on them, and both are in the report's table.
- with no cause, when the last month compared is below `min_months`, so that a gate set to
  stop on unevaluated records stops.

For a table made from restarts, `every_month: false` compares the month ends that both
have.

What the difference tests is whether the two curves agree for this release in this run. It
does not test either against the ocean, or anything both share, such as the forcing, the
grid or the circulation. The error of a product is one call,
`difference(the production run's table, the explicit table)`, not a sum of two.

## Are the sensitivities a run will read usable

A CDR-Lite run reads `ddic_dco2` and `ddic_dalk` from the `_cdrgas` files of an earlier
run. Where a value is not finite, is a fill, or is not above 0, a cell gets no gas
exchange, or a wrong one, without a message.
{func}`~ocean_metrics.cdr_lite.sensitivities` reads every record before the run starts:

```yaml
  - title: "Sensitivities"
    check:
      call: "ocean_metrics.cdr_lite:sensitivities"
      args:
        files: ["{gas}"]
        grid: "{grid}"
        dco2_range: [5.0, 25.0]   # your own; no range is built in
        dalk_range: [0.6, 1.1]
```

| Record | Value |
|---|---|
| `cdr_sensitivity.unusable` | the most ocean cells inside the outer ring without a usable value in either field, in one record; with the date and place of one |
| `cdr_sensitivity.outside` | the most cells with a usable value outside its range, in one record. The ranges alone judge nothing: give this id a limit |
| `cdr_sensitivity.min`, `.max` | of each field's usable values: always `info` |

```yaml
checks:
  cdr_sensitivity.unusable:
    stop: {above: 0}
    basis: "A cell without a sensitivity exchanges no gas."
  cdr_sensitivity.outside:
    report: {above: 0}
    basis: "Your own: the ranges are what you expect of this region."
```

Files that are missing or damaged, have no record, or lack a field give `unevaluated`
records with the cause `fault`.

### Silent and faulty cells, by site

The model writes 0 in both fields where it computed no sensitivity. Give `places` to tell
these *silent* cells apart from the *faulty* ones and to count them near your sites. A
faulty value is not finite, is a fill, is below 0, or is 0 in one field only.

```yaml
      args:
        files: ["{gas}"]
        grid: "{grid}"           # needs lon_rho and lat_rho
        dco2_range: [5.0, 25.0]
        dalk_range: [0.6, 1.1]
        places: "/data/places.yaml"
```

The list of places is the one [low salinity](checks.md#low-salinity) reads. Only its
`sites` are used:

```yaml
source: "where the positions come from"
sites:
  within_km: 50.0       # your own
  below: [1.0]          # required by the list, not used here
  at:
    - {name: site_1, lat: 30.0, lon: -40.0}
```

With `places`, these come after the records above, which do not change:

| Record | Value |
|---|---|
| `cdr_sensitivity.silent` | the most silent cells in one record. The message counts the different cells and cell-records, and names five cells |
| `cdr_sensitivity.faulty` | the faulty cell-records of all records |
| `cdr_sensitivity.silent_near.<site>` | the silent cell-records whose cell center is within `within_km` of the site: `info`, with the count of each month that has any |

Your limits file must then name `silent` and `faulty`. Without an entry they are
`unevaluated`. An entry for the sites is optional:

```yaml
checks:
  cdr_sensitivity.silent:
    stop: {above: 20}      # made-up numbers
    report: {above: 0}
    basis: "Your own."
  cdr_sensitivity.faulty:
    stop: {above: 0}
    basis: "A faulty value is never expected."
  cdr_sensitivity.silent_near.*:
    report: {above: 0}
    basis: "Your own."
```

In these records and their table, a date is the **middle** of a record's averaging
window: noon of the day for a daily mean, the instant itself for an instantaneous record.
The month of a record is that of this date. So a daily mean stamped the first of a month
at 00:00 counts in the month before, and an instant then counts in the month that begins.
`cdr_sensitivity.unusable` gives the end of the window.

Records with the same window (begin and end equal to the second), as files that overlap
have, count as one in these. A cell is silent, or faulty, in that window if it is so
in any copy, also where the copies differ, and counts once. So a cell that is silent in one
copy and faulty in another counts as both. The message of `silent` says how many records
share a window with one already counted.

The table has a `kind` column:

* `cell`: each silent cell, with `row` and `column` (counted from 0), `lat`, `lon`, its
  `records`, `first` and `last`. At most 1,000 cells, those with the most records.
* `site`: each site and `month`, with `within_km` and `silent_records`.

A site with no ocean cell inside the outer ring within `within_km` is `unevaluated`, and
its `silent_records` are blank. A grid without `lon_rho` and `lat_rho` makes all the new
records `unevaluated`. A list of places that is wrong or has no `sites` raises an error.

(river-places)=
### Silent cells away from rivers, and in salty water

A sensitivity can be missing for a reason you accept, such as the nearly fresh water at a
river mouth. To check that the silent cells are only there, list the river mouths as
`points` in your list of places and give three more arguments, all together, with
`places` (a [fourth](covering-salinity) is optional):

```yaml
# places.yaml, made-up names and numbers
source: "Your own, so that others can check it."
within_km: 60.0                 # the reach of a point that gives none
points:
  - {name: river_one, lat: 31.0, lon: -45.0}
  - {name: river_two, lat: 34.0, lon: -43.0, within_km: 120.0}
  - {name: strait_one, lat: 28.0, lon: -50.0}
sites:
  within_km: 50.0
  below: [1.0]
  at:
    - {name: site_1, lat: 30.0, lon: -40.0}
```

```yaml
      args:
        files: ["{gas}"]
        grid: "{grid}"
        dco2_range: [5.0, 25.0]
        dalk_range: [0.6, 1.1]
        places: "/data/places.yaml"
        salinity_files: ["{run}"]      # of the run that wrote the sensitivities
        salty_from: 25.0               # made up: state your own
        points_left_out: ["strait_*"]  # points that are no river places; [] for none
        covering_salty_from: 25.0      # optional, made up: see "Which salinity"
```

A *river place* is a point that no pattern of `points_left_out` matches
({func}`fnmatch.fnmatchcase`). A cell is in it if it is within the point's `within_km`, or
the list's. A cell in several places belongs to the one with the nearest point, and at equal
distance to the one with the larger reach. A pattern that matches no point, patterns that
leave no point, and a list without `points` raise an error.

Two records come after `silent_near.<site>`, and with `covering_salty_from` a third:

| Record | Value |
|---|---|
| `cdr_sensitivity.silent_outside_places` | the silent cell-records in cells outside every river place. The message names five cells with their nearest river place and its distance, or, when there are none, gives the silent cells and cell-records in each place. `where` and `when` are the first, by date and then by cell |
| `cdr_sensitivity.silent_salty` | the silent cell-records whose surface salinity over their own window is `salty_from` or more. The message gives the highest salinity in an averaged window and at an instant, and names five salty ones. `where` and `when` are the saltiest salty one. With `covering_salty_from` it counts only the cell-records with a record of their own window, and says how many are left to the next record |
| `cdr_sensitivity.silent_salty_covering` | only with `covering_salty_from`: the silent cell-records judged from a mean that covers their window whose salinity in it is `covering_salty_from` or more. The message says how many were judged so, in how many windows, the length of the means, and the highest value with its cell, its own window and the mean's. `where` and `when` are the saltiest salty one |

A cell in a window that files share counts once, as in `silent`. Your limits file must
name each of these records, as it names `silent` and `faulty`. Without an entry they are `unevaluated`.

**Which salinity.** The last `s_rho` level of `salt`, from the record of `salinity_files`
with the same begin and end, to the second, as the sensitivities' record. The times inside
the files count, not their names. A daily mean takes the average file's record of that day,
an instant the restart record at that instant. A segment's first instant is in the restart
of the segment **before** it, so give that one too. The first segment of a run has no
earlier restart, so a silent cell at the run's first instant is `unevaluated` unless a file
with that instant is given by path. An average file must hold each record's window
(`avg_begin_time`, `avg_end_time`): a record without one is taken as an instant. A record
whose whole surface level is 0 or unusable was never written, as a killed job leaves it,
and counts as not there. Where several records have the window, each cell takes the highest
usable value. In a folder, the `*_avg.*.nc` and `*_rst.*.nc` files are taken; files without
`salt`, such as BGC averages, are passed over. A file or pattern is taken as it is. The
files are opened only if a cell is silent, and only the surface is read, in the box around
the silent cells that a record is read for.

(covering-salinity)=
A run can write salinity as means of several days and the sensitivities daily; no record
then has a day's window. Give `covering_salty_from` to judge such a silent cell-record
from a mean that covers it: one that begins at or before the record's begin and ends at
or after its end. The salinity of a longer mean says less about one day than the day's
own, so these are counted apart, against a line of their own.

* Only a window that no written record has as its own is looked up so. A cell whose own
  record holds no usable value stays without salinity.
* The shortest covering mean counts. A mean that was never written is passed over for
  the next shortest. Of several means as short, each cell takes the highest usable value;
  if none is usable there, the cell stays without salinity.
* An instant is never judged from a mean.

**When some salinity is missing.** If any silent cell-record has no salinity,
`silent_salty` is `unevaluated` (`fault`), whatever else was found: no limit can pass it.
With `covering_salty_from`, a cell-record has none if neither its own window nor a
covering mean gives it one, and then `silent_salty_covering` is `unevaluated` too.
The messages still give the salty ones found, the highest salinity and (in
`silent_salty`) the windows without one. The same if the files cannot be found or read; the other records are as they would
be.

A limits file judges them, for example to stop on any of the first two and report the third
(made-up limits):

```yaml
checks:
  cdr_sensitivity.silent_outside_places:
    stop: {above: 0}
    basis: "Your own."
  cdr_sensitivity.silent_salty:
    stop: {above: 0}
    basis: "Your own."
  cdr_sensitivity.silent_salty_covering:  # only with covering_salty_from
    report: {above: 0}
    basis: "Your own."
```

The table's `cell` rows gain:

| Column | What it holds |
|---|---|
| `place` | the river place the cell is in, else the nearest one |
| `place_km` | the distance to that point |
| `in_place` | whether the cell is in it |
| `mean_records`, `instant_records` | its records of averaged windows and of instants; together `records` |
| `highest_salinity` | the highest over its records' own windows; blank if there is none |
| `no_salinity_records` | its records with no salinity; with `covering_salty_from`, with neither |
| `covering_records` | only with `covering_salty_from`: its records judged from a covering mean |
| `highest_covering_salinity` | only with `covering_salty_from`: the highest of those; blank if there is none |

(slow-cells)=
### Cells that exchange slowly

The gas transfer velocity is divided by `ddic_dco2`, so a tracer in a cell with a large
value exchanges slowly. To see where those cells are and how often they are near your
sites, give `slow_above` with `places`, a value of `ddic_dco2` above which a cell counts
as slow:

```yaml
      args:
        files: ["{gas}"]
        grid: "{grid}"
        dco2_range: [5.0, 25.0]
        dalk_range: [0.6, 1.1]
        places: "/data/places.yaml"
        slow_above: 40.0         # a made-up number
```

It changes `.min` and `.max` and adds records after those of `places`, all `info`, so your
limits file needs no entry for them:

| Record | What it gives |
|---|---|
| `cdr_sensitivity.min`, `.max` | the value as before, now with `where` and `when`; the message adds the cell and the record's averaging window. Of equal values: the earliest record, then the first cell |
| `cdr_sensitivity.outside_cells` | the different cells that were outside their range in any record. The message counts the cell-records and names the five cells with the most, with their first and last date. It gives the smallest and largest longitude and latitude of all of them, which `where` holds too (`lon_min`, `lon_max`, `lat_min`, `lat_max`) |
| `cdr_sensitivity.slow_near.<site>` | the cell-records within `within_km` of the site with a usable `ddic_dco2` above `slow_above`, whatever `ddic_dalk` holds |

`slow_near` gives each month that has any, for example (made-up numbers):

```text
12 cell-record(s) within 50 km of site_1 have ddic_dco2 above 40. By month, of all the
cell-records read there: 2012-03: 9 of 620 (1.45 %), largest 71.5; 2012-04: 3 of 600
(0.5 %), largest 44.2
```

Records with the same window count once here too: a cell is outside its range, or slow, in
that window if it is so in any copy. The share is of all the ocean cells near the site in
every window of the month, silent and faulty ones too. A value equal to `slow_above` is not
slow. The extremes of `.min` and `.max` are taken over all copies. Their `when` is the
**middle** of the record's window (`.unusable` gives the end).

In an averaged record the model writes the harmonic mean of `ddic_dco2`, which keeps the
window's mean of 1/`ddic_dco2`. So a short slow spell inside a window hardly shows: "slow"
means slow in the record's mean.

The table gains a row of kind `outside` for each cell outside its range, with the columns
of the `cell` rows and the same limit of 1,000. Its `site` rows gain `cells` (ocean cells
near the site), `cell_records`, `slow_records`, `slow_pct` and `largest` (the largest
usable `ddic_dco2`, blank if there is none). A site with no ocean cell near it is
`unevaluated`, and these columns are blank.

If the grid's cells cannot be placed, `outside_cells` and `slow_near` are `unevaluated`,
and `.min` and `.max` are as without `slow_above`.

(late-days)=
### Days in silent and slow cells

A release's tracer in a silent cell exchanges no CO2 that day, and in a slow cell it
exchanges slowly. Either way the efficiency at a given time reads lower than it would. Two
checks say for how many days, and estimate how much that costs. A release's tracer here is
its alkalinity tracer, or its DIC tracer where the release is of DIC alone.

The run writes each tracer's depth integral every day, but its surface value only in the
restarts. So the days are counted on the depth integral, and each day is multiplied by a
factor read at the restarts.

**1. When a segment has ended**, before its restart is moved or deleted, read the factor
with {func}`~ocean_metrics.cdr_lite_late_days.surface_factor`:

```yaml
  - title: "Surface factor"
    check:
      call: "ocean_metrics.cdr_lite_late_days:surface_factor"
      args:
        files: "{run}/*_rst.*.nc"
        grid: "{grid}"
        forcing: "{forcing}"
        output: "{tables}/factor_segment_1"   # written as .csv
        shallow: 20.0        # m, made up: state your own
        least_share: 0.001   # made up: state your own
```

For each restart (the last record of each file) and each release that had begun:

* *top share*: the share of the top level's tracer (concentration times cell area) that is
  in water at most `shallow` deep, by the grid's `h`;
* *column share*: the same share of the tracer integrated over depth (each level's
  concentration times its thickness, with the restart's own `zeta`, times area);
* `cdr_lite.surface_factor.<release>` is top share over column share.

It is `unevaluated`, with no cause, where the column share is under `least_share` or a
share is not above 0: that is ordinary for a release that never came near shallow water.
Give each segment its own `output`: a table is replaced whole, and only if the run has a
factor, for the same release and restart, wherever the table holds one. Else it is kept,
nothing is written, and an `(all)` record, `fault`, says which factors are not there: give
another `output`, or remove the table.
If the run interpolated its forcing in time, give `time_interpolation: true` to both
checks.

**2. Once the release run has ended**, or as far as it has come, count the days with
{func}`~ocean_metrics.cdr_lite_late_days.late_days`:

```yaml
  - title: "Late days"
    check:
      call: "ocean_metrics.cdr_lite_late_days:late_days"
      args:
        files: ["{run}"]               # the _cdrtrc window means
        sensitivities: ["{gas}"]       # the _cdrgas files the run read
        grid: "{grid}"
        forcing: "{forcing}"
        factors: "{tables}/factor_segment_*.csv"
        restarts: [2012-02-01, 2012-03-01]   # every restart the run wrote
        slow_above: 40.0               # made up
        unread_factor: 5.0             # made up
```

In each window of the output, the release's share of depth-integrated tracer (`int_z_`
times area, with its sign) is taken in the silent cells and in the slow ones (a usable
`ddic_dco2` above `slow_above`) of the sensitivity record with the same window. A share
times the window's length in days, summed from the release's start, gives days. The window
in which a release begins counts whole. Where files give a window more than once, a cell is
silent, or slow, if it is so in any copy; one that is silent in one and slow in another is
both.

Each day's factor is the larger of the factors at the restart before it and the restart
after it (and at any inside it), and never under 1. Before a release's first restart it is
that one's, and after its last, the last's. A restart listed in `restarts` that has no
factor, because no table has it or it could not be evaluated there, counts
`unread_factor`; so does every day of a release with no restart since it began. A time
that only a table holds counts as if it were listed in `restarts`, and `late_days_read`
says so.

| Record | Value |
|---|---|
| `cdr_lite.silent_days.<release>` | days in silent cells, on the depth integral; the message gives the largest share of a day and its date |
| `cdr_lite.slow_days.<release>` | the same for slow cells |
| `cdr_lite.late_days.<release>` | each day's silent and slow share times its factor, summed; the message gives the smallest and largest factor used and on how many windows (days, for daily output) it was the stand-in |
| `cdr_lite.steepest_rise.<release>` | the largest rise in a day of the release's efficiency, from 0 at its start |
| `cdr_lite.late_efficiency.<release>` | the size of the late days (with `signs_apart`, of their larger part) times the steepest rise: how much too low the efficiency may read (an estimate) |
| `cdr_lite.late_efficiency_by_day.<release>` | with `by_day`: each window's late days times the efficiency's rise per day in it, summed; the size of the sum (an estimate) |
| `cdr_lite.late_efficiency_by_day_largest.<release>` | with `by_day`: that sum where it was largest in size on the way, with its sign; the message gives the date |
| `cdr_lite.most_late_days_a_day.<release>` | with `by_day`: the most late days a day of any window with days above 0 |
| `cdr_lite.late_days_read` | what was read; `unevaluated` if a cell of a sensitivity record used is faulty, or a read failed |

All are `info`, so your limits file needs no entry (one for `cdr_lite.*` judges them all),
and the report has one row for each release with the same numbers, but for the last two of
`by_day`.

`late_efficiency` estimates how much too low the efficiency may read because of the late
days. It is neither a bound nor a correction.

Late days are the sum of days above 0 and days below 0 (a tracer below 0), which cancel.
With `signs_apart: true` (default `false`), `late_efficiency` is the larger in size of
those two parts times the steepest rise, and its message gives both parts when both are
there; the table's `late_efficiency` follows, and every other record stays the same, but
for the sum of `by_day` (below).

**The same, day by day.** `late_efficiency` charges every late day the steepest rise of
the whole curve. Where the steep day is not among the late ones, that can be several times
too much. With `by_day: true` (default `false`), each release also has
`cdr_lite.late_efficiency_by_day.<release>`, and the table that column: each window's late
days times the rise per day of the release's efficiency in that same window (also where it
falls), summed, and the size of the sum; with `signs_apart`, the larger in size of the sums
over the windows with days above 0 and below 0. Its message gives `late_efficiency` beside
it and the late days by calendar month. Use it when `late_efficiency` is large and you need
to know whether the late days fall where the curve is steep.

Its message also says which way: a sum below 0, from late days while the efficiency falls
or from days below 0 while it rises, means that the efficiency may read too high.

It too is an estimate, not a bound, and it can be too small in two cases. The message has
a number for each, and each is also a record of its own, which a limits file can judge:

* It takes a late day to cost what the curve gained on that day, and a window where most
  of the tracer is late hardly rises, so it is charged almost nothing. The message gives
  the most late days a day of any window with days above 0
  (`cdr_lite.most_late_days_a_day.<release>`). From about 0.5 on, such days can cost more
  than twice what they are charged, here and in `late_efficiency`.
* It is the sum at the end of the output. Where the efficiency falls, the sum falls too
  (with `signs_apart` as well), so a longer run can give a smaller number. If the sum was
  larger in size before, the message gives it, with its sign, and the date: take that for
  the curve at that date. `cdr_lite.late_efficiency_by_day_largest.<release>` is that
  number, or the sum at the end if it was never larger: above 0 where the efficiency may
  read too low, below 0 where it may read too high. Give a limit on it both an `above:`
  and a `below:`: with one alone, a large value of the other sign passes.

It is no larger than `late_efficiency` where the
efficiency never falls faster in a window than it ever rose, and the late days have one
sign or `signs_apart` is on: no window is then charged more than the steepest rise.
Otherwise it can be larger.

Two choices put `late_efficiency` high (the first counts in the by-day value too):

* a day's factor is the larger of those at the restarts around it;
* every late day is charged the steepest rise in a day of the release's own curve.

It can also miss some:

* restarts can be months apart, and a plume can pass through shallow water between them,
  where its factor is then higher than at either;
* the steepest rise is that of a curve the late cells have already flattened: with a
  steady late share p, `late_efficiency` is low by the factor 1/(1 - p), about 10 % at
  p = 0.1;
* a spell of slow days costs up to about one day more than it lasts, because the model
  interpolates `ddic_dco2` between the middles of the days;
* sensitivity records at an instant, as at the edges of a run's segments, are not counted;
* parts of a tracer with opposite signs cancel in a share, and days above and below 0
  cancel in the sum (with `signs_apart`, only those within one window);
* the depth integral of a day is its mean, and slow means slow in that day's mean.

A release whose days cannot be counted from some date on (no sensitivity record for a
window, a gap or an overlap in the output, a depth integral that is missing, not finite or
adds up to 0, a read that fails) is `unevaluated` with the cause `fault`, and the message names the date. One
that has not begun by the last window is `not_due`. Where the efficiency cannot be
evaluated, only `steepest_rise`, `late_efficiency` and the records that `by_day` adds are
`unevaluated`.

## Do the sensitivities repeat one year

A CDR-Lite run longer than the run that wrote its sensitivities reads copies of that
run's last year, with new dates.
{func}`~ocean_metrics.cdr_lite.repeated_year` compares every record of the copies with
the source record of the same month, day and time of day, in every ocean cell inside the
outer ring, bit for bit, and counts the records that the copies lack:

```yaml
  - title: "Repeated sensitivities"
    check:
      call: "ocean_metrics.cdr_lite:repeated_year"
      args:
        files: ["{gas}"]                     # the copies
        source_files: ["/data/control/output"]
        grid: "{grid}"
        source_year: 2010
        years: [2011, 2012]                  # the years the copies must hold
```

| Record | Value |
|---|---|
| `cdr_repeat.different` | the records of `files` with a cell that differs in `ddic_dco2` or `ddic_dalk`; with the date and place of the first |
| `cdr_repeat.missing` | the records that `years` ask for and `files` lack; the message names the first and counts them by year |
| `cdr_repeat.unmatched` | the records of `files` at the time of an earlier one, of a year not in `years`, or of a date the source year does not have |
| `cdr_repeat.read` | the records compared and the years they cover: always `info` |

No limits ship for the first three:

```yaml
checks:
  cdr_repeat.different:
    stop: {above: 0}
    basis: "A repeated record is the source record."
  cdr_repeat.missing:
    stop: {above: 0}
    basis: "The copies hold every record of their years."
  cdr_repeat.unmatched:
    stop: {above: 0}
    basis: "Every record is one that was asked for."
```

The source year runs from after 00:00 on 1 January up to and including 00:00 on the next
1 January, so a copy's record at 00:00 on a 1 January is compared with the latter. A
29 February is compared with 28 February when the source year has none. Where two source
files hold the same time, the first is used, as the model reads it; the message of `read`
says how many were left out and how many of those differ. Give `source_files` in the
order the run lists them.

`missing` goes by the dates of the source year: each of them in every year of `years`, the
one at 00:00 on 1 January as the instant that ends the year. A common year takes no
29 February; a leap year repeats 28 February on the 29th when the source year has none. A
record that the source year itself lacks is not asked for.

Where no record is compared, `different` and `read` are `unevaluated`; where the source
year holds no record, `missing` is too. All four are where a file is absent or damaged,
has no record or lacks a field or a time, where `ddic_dco2_time` and `ddic_dalk_time` are
not the same times in days, or where the files do not all count from one reference date.
Their cause is `fault`.

## Limits for signed tracers

CDR-Lite tracers are anomalies: DIC a release removed is negative. The shipped `*` limit
takes them for concentrations and [`om.health`](run-health.md) reports each one as
negative. An entry of your [limits file](checks.md#limits) judges one tracer of one
release, by its whole name:

```yaml
ranges:
  CDR_DOR_DIC1:
    report: {below: -2000.0, above: 10.0}
    basis: "DIC removed is negative, and more than seawater holds cannot be removed."
```

`om.health` also reports `health.all_zero` for the tracers of a release that has not
begun; that is expected.

## By calendar month, with what left the domain

`monthly` turns a run's output into one row for each release and calendar month, adds up
what left through the open boundaries from the `_uscl` files, and says how much too low
that can make the efficiency. On a `check:` page of a [suite](suites.md):

```yaml
pages:
  - title: Monthly curves
    check:
      call: ocean_metrics.cdr_lite_curves:monthly
      args:
        files: [segment1/output, segment2/output]
        grid: grid.nc
        forcing: cdr_forcing.nc
        output: /absolute/path/to/tables/run1_monthly
        beta_ref: 0.85
        repeated_from: 2001-01-01  # optional
        by_side: true              # optional
```

or from Python:

```python
from ocean_metrics.cdr_lite_curves import monthly

records = monthly(
    "output/", "grid.nc", "cdr_forcing.nc", "/path/to/run1_monthly", beta_ref=0.85
)
```

It writes `run1_monthly.nc` and `run1_monthly.csv`. `files` are all the segments of the
run, with the `_cdrtrc` windows (with the gas exchange) and the `_uscl` windows
(`do_upscale`). `time_interpolation` and `time_step` are as above.

`beta_ref` has no default: it is your choice. `bound` is a bound only if `beta_ref` is at
least the largest mole of DIC taken up for a mole of alkalinity **anywhere the water that
left may go**, not only in the region: with 0.8, and water that goes where it is 0.9, the
efficiency can be too low by more than `bound`. Colder water has a larger value, and 1 is
always enough. `bound` counts what had left by its month's end: tracer that has left and
comes back later is no longer counted, so the uptake it missed while it was outside is not
in `bound`. A whole `_uscl` file is held in memory at a time.

`repeated_from` is the date from
which the run's carbonate sensitivities are an earlier year's again. `by_side` adds what
left through each open side, and where along it.

### The monthly table

A row stands for the **end** of its month (UTC) and is cumulative from the release's
start. `month` `2012-02` has `time` 2012-03-01 00:00. The table has `release`, `kind`,
`tracers`, `lon`, `lat`, `depth`, `release_start`, `release_end` and these, the first
eight as [above](#the-table):

| Name | Unit | What it holds |
|---|---|---|
| `month` | | `YYYY-MM`, the month that the row ends |
| `time` | | the month's end, 00:00 UTC |
| `days_since_start` | days | `time` minus `release_start` |
| `co2_uptake`, `alkalinity_added`, `dic_removed`, `amount_added`, `efficiency` | | as above, at the month's end |
| `alkalinity_in_domain`, `dic_in_domain` | mol | the anomalies in the domain, a mean over the month's last window |
| `exported_alk`, `exported_dic` | mol | what left through the open boundaries, outward positive |
| `share_left` | 1 | `exported_alk / alkalinity_added`; for a release of DIC alone `-exported_dic / dic_removed`. Positive when what was released has left |
| `bound` | 1 | the most that `efficiency` can be too low because water left: `(beta_ref * exported_alk - exported_dic) / amount_added`, without the first term for DIC alone |
| `repeated` | 1 | 1 where the month ends after `repeated_from` |
| `uptake_repeated` | 1 | the uptake since `repeated_from`, over `amount_added` |
| `exported_alk_<side>`, `exported_dic_<side>` | mol | the part of `exported_alk` and `exported_dic` that left through the `north`, `south`, `east` or `west` side; empty for a side that the files do not have |
| `left_lat_<side>`, `left_lon_<side>`, `left_depth_<side>` | degrees, m | the mean latitude, longitude and depth (down from the surface) at which the released tracer left through that side |
| `problem` | | why the month has no number; empty if it has |

`repeated` and `uptake_repeated` are there only with `repeated_from`, and the columns by
side only with `by_side: true`. A negative `bound` is
reported as it is. For a release of alkalinity it says that more DIC left than `beta_ref`
times the alkalinity: `beta_ref` is too small, or the input is wrong. `share_left` here is
measured at the boundaries, not the residual of the table by window.

The mean place of a side is of the outward fluxes of the released tracer (alkalinity; a
release of DIC alone: DIC) since the release began, each weighted by its size and placed at
the center of the outermost cell. Outward is what each window's mean says: what went out and
came back within a window has canceled. What came back later is taken from the export of the
side, but not from the mean place. A mean place tells neither how much left, so read it
beside that side's export, nor how far it was spread: between two outflows there may be
none. It is empty while nothing has left through the side. A `lat_<side>` or `lon_<side>`
that cannot be used empties that coordinate alone, and `cdr.monthly.read` says so. Along a
side that crosses the date line the longitude is counted on without a jump, so it can lie
beyond the range that the files use.

A month has a row if the run's windows reach its end. A run that ends inside a month has
no row for it, and `cdr.monthly.read` says so. A month in which a window of either stream
is missing, unwritten or overlapping has no number, and neither has any later month of
that release. Overlapping `_cdrtrc` windows take the whole run. A month whose end falls
inside a window of either stream (windows of 5 days, say) has none, but later months do;
nothing is interpolated. A fault in the `_cdrtrc` files after the last month end takes no
number; `cdr.monthly.read` says it. An export of a release's tracers before the release
begins is a fault of that release, as a CO2 flux then is.

`cdr.monthly.read` names the open sides counted: a side that no `_uscl` file has is not
counted, and nothing else here says so. The `closure` record of
[the budget check](#does-the-budget-close) would see that loss.

### Records and limits

| `id` | quantity | value |
|---|---|---|
| `cdr.monthly.bound` | each release | the largest `bound` over the months, with the month; no level |
| `cdr.monthly.bound_lowest` | each release | the smallest `bound` over the months, with the month; no level |
| `cdr.monthly.share_left` | each release | `share_left` at the last month; `info` |
| `cdr.monthly.read` | `(all)` | the number of months; `info`, with the windows and segments read |

A release with any month that could not be evaluated is `unevaluated`. The package ships
no limit for `bound` or `bound_lowest`: each is `unevaluated` until you give it one:

```yaml
checks:
  cdr.monthly.bound:
    report: {above: 0.2}
    basis: "made-up numbers"
  cdr.monthly.bound_lowest:
    report: {below: -0.001}
    basis: "made-up numbers; not 0, because rounding alone can give -1e-11"
```

## A lower edge below a curve

Where part of each month's rise in efficiency may be too much, `lower_edge` draws a second
curve below, from a share of that rise by calendar month. It reads a finished monthly table
and writes it again with one more variable, `efficiency_low`; the run is not read again, and
the table that is read stays as it was.

```yaml
pages:
  - title: Lower edge
    check:
      call: ocean_metrics.cdr_lite_curves:lower_edge
      args:
        table: /absolute/path/to/tables/run1_monthly.nc
        bands: [north_band.yaml]
        output: /absolute/path/to/tables/run1_monthly_edge
```

A band file says which releases it is for (names or
[`fnmatch`](https://docs.python.org/3/library/fnmatch.html) patterns, upper and lower case
apart), the share of the rise in per cent for each month 1 to 12, and on what basis. These
numbers only show the form:

```yaml
site: north  # optional label
releases: ["north-*"]
basis: "made-up numbers"
share_of_rise_pct: {1: 5, 2: 5, 3: 5, 4: 5, 5: 10, 6: 10,
                    7: 20, 8: 20, 9: 20, 10: 10, 11: 5, 12: 5}
```

With `E(m)` a release's `efficiency` at the end of its month `m`, and `E(0) = 0`:

```
W(m) = sum over k = 1..m of share(calendar month of k) / 100 * max(E(k) - E(k-1), 0)
efficiency_low(m) = E(m) - W(m)
```

A month in which the efficiency falls adds nothing, and the next rise counts from the lower
value. The first month without a number ends the edge: that month and every later one of the
release have none. A release whose first month is not in the table gets no edge, and a
matched release without one is named in the record with the reason. `efficiency_low` is an
estimate, not a limit on the error. It is empty for a release that no file matches, and in
the CSV it follows `efficiency`. A key or month given twice in a band file raises.

The record of each file is `cdr.band.<site, or the file's stem>`, `info`, with the releases
matched and the widest band, in size and as a share of the curve. A file that matches no
release says so; they are `unevaluated` when no file matches any. A release matched by two
files raises, so give all band files to one call.

## A page of curves

`curves` draws the efficiency of every release against the months since it began: one
figure for each site, and one with a small panel for every site. It reads the tables of
`monthly` or `lower_edge`, of one run or several, and a file that names the sites.

```yaml
pages:
  - title: Curves
    check:
      call: ocean_metrics.cdr_lite_curves_page:curves
      args:
        tables: [/absolute/path/to/tables/run1_monthly.nc]
        sites: sites.yaml
        flag_from: 0.02  # optional; made-up numbers
        cut_from: 0.1  # optional
        edge_after_cut: true  # optional
```

or from Python:

```python
from ocean_metrics.cdr_lite_curves_page import curves

result = curves("run1_monthly.nc", "sites.yaml", flag_from=0.02, cut_from=0.1)
result.records
figure = result.figures["overview"]()  # a matplotlib figure
```

The sites file keeps its order. `releases` are names or
[`fnmatch`](https://docs.python.org/3/library/fnmatch.html) patterns, upper and lower case
apart; `notes`, optional, stand whole under the site's title. Beside `sites`, the optional
`elsewhere` names releases that are shown on another page on purpose:

```yaml
sites:
  - name: North
    releases: ["north-*"]
    notes: ["What a reader of these curves should know."]
  - name: South
    releases: [south-january, south-april]
elsewhere: ["test-*"]
```

A key given twice in the file raises.

How to read the figures:

- A point is a month's end, at `days_since_start` over the mean length of a month
  (365.25 / 12 days), so curves that began in different months share one axis.
- All panels of the page have the same axes. There are panels for releases that add
  alkalinity, for `kind` `mixed` (alkalinity and DIC) and for `kind` `dor` (removes DIC).
  A panel without a curve says so.
- The color and marker say the start month. Releases of one site, kind and start month
  also differ in line style and in how the marker is filled, and are named in the site's
  legend.
- The dashed vertical line says for how many months every release with a curve or area has
  numbers. A curve may be cut before it.
- Every line has a marker at its first and at its last month.
- In the overview, the tag of a panel that lacks a release says how many it has, as in
  "+Alk, 3 of 4".
- Months with `repeated` = 1 are dotted.
- From a release's first month with `bound` of at least `flag_from`, the area between the
  curve and curve + `bound` is filled; its upper edge is a thin line in the release's color
  and line style.
- From a release's first month with `bound` of at least `cut_from`, neither the curve nor
  its dashed line at `efficiency_low` is drawn, only that area, which begins at the last month of the line. A
  short upright bar stands there: from the next month on the bound is that large. A release
  cut in its first month has the bar where its area begins, and a legend entry of its own.
  Both hold to the release's end, also if `bound` falls again.
- With `edge_after_cut: true` (it needs `cut_from`), the bottom of that area has a thin
  line, too, from the cut on, so that areas that lie over each other can be told apart,
  and the legend says that only the band is drawn there. No record and no table changes.
- A light area below a curve, down to a thin dashed line at `efficiency_low`, is the
  estimate of [`lower_edge`](#a-lower-edge-below-a-curve): "may be too high: an estimate".
- A curve stops before the first month without an efficiency and, unless it is cut, has a
  white cross there. Nothing is interpolated, and later numbers are not drawn.
- Under a site's notes stands each release that has no curve or ends early, with its
  reason.

With more than about 30 sites, the overview is taller than a page.

The records are `cdr.curves.<site>`, `info`, with the number of curves drawn as the value;
they say how long the releases have numbers, how many curves of the page are cut before the
dashed line, the first flagged and cut month, and any release without a curve or ending
early. A release cut in its first month is not a curve drawn. A site none of whose releases
has a number is `unevaluated`. So is `cdr.curves.(unassigned)`, which lists the releases of
the tables that neither a site nor `elsewhere` names. With `elsewhere`,
`cdr.curves.(elsewhere)`, `info`, lists those releases, with their number as the value, and
any pattern that matches nothing; they are not drawn and do not count in the shared axes or
the dashed line. A release matched by two sites, or by a site and `elsewhere`, raises. So
do two releases of one name, in one table or in two: give a run's `monthly` table or its
`lower_edge` table, not both.

The report's CSV has a row for each release: `release`, `site` (empty for an unassigned
release, `(elsewhere)` for one shown elsewhere), `kind`, `start`, `months` (with a number),
`months_drawn` (to the cut), `flagged_from`, `cut_from` and `last_value`, the last number,
also where the curve is cut before it.

## Does the width of a release matter

`width_test` compares three releases that differ only in their width: narrow, standard and
wide, from one or more monthly tables.

```yaml
pages:
  - title: Width
    check:
      call: ocean_metrics.cdr_lite_curves:width_test
      args:
        tables: [/absolute/path/to/tables/run1_monthly.nc]
        groups:
          - name: site1
            releases: [site1-narrow, site1-standard, site1-wide]
            mean_square_radius: [1.0e+8, 2.0e+8, 4.0e+8]  # m2
        from_month: 2
```

`mean_square_radius` is each release's mean square distance from its center, in m². The
[release table check](checks.md#a-release-forcing-file-against-its-table) reports the root
of it in km: the `radius_km` column of its table, beside the `release_table.radius`
records (whose value is that radius over `hsc`). Give `(1000 * radius_km) ** 2`.

At each month end, with `E1, E2, E3` the efficiencies and `q1, q2, q3` the areas:

- `D = ((E3 - E2)/(q3 - q2) - (E2 - E1)/(q2 - q1)) / (q3 - q1)`
- shape: `q2**2 * |D| / 3`. With the areas in the ratio 1/2 : 1 : 2 this is
  `|E3 - 3 E2 + 2 E1| / 4.5`.
- sensitivity: `max(|E1 - E2|, |E3 - E2|)`

The months compared are those that end `from_month` calendar months after the release's
start or later, up to the last for which all three have a row. The records are
`cdr.width.shape.<name>` and `cdr.width.sensitivity.<name>`, the largest value with its
month, and the table has every month. Both are `unevaluated` when a release is not in
exactly one table, the three differ in kind, start, end, place or amount added, or one
lacks a number for a month. Not compared, and so yours to see to: whether the tables were
made with the same forcing, grid and `repeated_from`; and narrow and wide given in the
wrong order, with their areas in the wrong order too. A limits file judges them:

```yaml
checks:
  cdr.width.shape.*:
    report: {above: 0.3}
    basis: "made-up numbers"
  cdr.width.sensitivity.*:
    report: {above: 0.4}
    basis: "made-up numbers"
```

## Beside a published source's curves

`beside` puts the efficiency of your releases beside the curves that a published source
gives for the same places, release by release and month by month since each release began.
Give it the monthly tables of one or more runs, and a CSV file of the published curves,
joined by the release's name:

```
release,area,nearest,months_since_start,efficiency
north-jan,12,yes,1,0.05
north-jan,12,yes,2,0.09
north-jan,13,no,1,0.04
north-jan,13,no,2,0.08
```

`months_since_start` is 1 for the release's first calendar month, and starts at 1 without a
gap. One area of each release has `nearest` `yes`, in all its months: the records compare
with it. Other areas are only in the table (and in the messages of
[`closes`](#how-much-of-the-difference-a-second-release-closes)). A release must start at
the first instant of a month.

```yaml
name: beside                          # the suite's name
limits: /absolute/path/to/limits.yaml # see below
pages:
  - title: Beside the published curves
    check:
      call: ocean_metrics.cdr_lite_curves:beside
      args:
        curves: [/absolute/path/to/tables/run1_monthly.nc]
        published: /absolute/path/to/published_curves.csv
        at: [1, 2]                    # months since the start
        range_from: 0.1               # made-up numbers
        apart: 0.2
        published_are_means: false    # optional
```

or from Python:

```python
from ocean_metrics.cdr_lite_curves import beside

result = beside(
    "run1_monthly.nc", "published_curves.csv", at=[1, 2], range_from=0.1, apart=0.2
)
```

Ours at month `m` is the value at the end of that month. Theirs is their month `m`; with
`published_are_means: true`, for a source that gives means of a month, it is the mean of
their months `m` and `m + 1`, so their last month has no value.

| `id` | value |
|---|---|
| `cdr.beside.read` | the number of releases compared; the message says what either side lacks |
| `cdr.beside.efficiency` | the largest efficiency of ours over every month of the releases in the CSV, with its release and month |
| `cdr.beside.ratio.<months>.<start month>` | the median over the releases of ours over theirs |
| `cdr.beside.apart.<months>.<start month>` | the share of the releases at which ours exceeds theirs by more than `apart` |

`<months>` is each of `at`, `<start month>` (`YYYY-MM`) each month in which releases start.
A release whose `bound` at that month is `range_from` or more is a **range** and is left
out of `ratio` and `apart`; a group of ranges alone is `unevaluated`. A published value of
0 or less at a release that is no range makes `ratio` alone a fault. Both records are
`unevaluated` when any published release of the group lacks a number at that month: not
yet due if the table simply does not reach that month, else a fault (also when the
release's last row since its start has no efficiency, after a lost record or when nothing
was added). A release that no table holds makes `cdr.beside.read` a fault, and the groups
are judged without it. When a file cannot be used, all records are faults, with `(all)` in
place of the start month; `(all)` also stands there when no published release is in any
table.

No record that could be made has a level, so give each a limit, or it is `unevaluated`:

```yaml
checks:
  cdr.beside.read:
    report: {below: 1}
    basis: "made-up numbers"
  cdr.beside.efficiency:
    report: {above: 0.95}
    basis: "made-up numbers"
  cdr.beside.ratio.*:
    report: {below: 0.2, above: 5}
    basis: "made-up numbers"
  cdr.beside.apart.*:
    report: {above: 0.5}
    basis: "made-up numbers"
  cdr.beside.closes.*:                # only with closes
    report: {below: 0, above: 1.5}
    basis: "made-up numbers"
```

The report's CSV has a row for each release, month and area that both have: `release`,
`lon`, `lat`, `release_start`, `months_since_start`, `month`, `efficiency`, `bound`,
`area`, `nearest` and `published`, the value at the month's end. With
`published_are_means: true` it has one more column, `published_mean`, the file's own
value for that month.

The comparison is no test of your run when the two differ in model, year or release.

### How much of the difference a second release closes

A source may have released over a much larger area than you did. Run beside each release a
second one that is, say, as wide as theirs, name it as the first one with a suffix
(`north-jan` and `north-jan-wide`), and put both in the curves tables. `closes` then says
which share of the difference from the published value the second one closes at a month's
end:

g = (second less first) / (published less first)

So g is 1 where the second release meets the published value, between 0 and 1 where it
moves towards it, above 1 where it goes past it and below 0 where it moves away.

```yaml
      args:
        curves: [/absolute/path/to/tables/run1_monthly.nc]
        published: /absolute/path/to/published_curves.csv
        at: [1, 2]
        range_from: 0.1               # made-up numbers
        apart: 0.2
        closes:
          suffix: -wide               # the second release's name after the first's
          least_apart: 0.05           # no g if published and first are closer than this
          least_difference: 0.02      # no g if first and second never differ by this much
```

All three have no default. There is one record `cdr.beside.closes.<months>.<release>` for
each of `at` and each release in the CSV, after the other records. Its value is g against
the `nearest` area, and its message names the area and gives g against the others. There
is no g, and the level is `info`, where

- published and the first release lie less than `least_apart` apart at that month,
- the two releases differ by less than `least_difference` at every month's end up to that
  month, or
- the `bound` of either at that month is `range_from` or more (a range).

A second release that is in no table, has another time or place than the first, or lacks
the month makes the record `unevaluated`, as does a published curve that lacks it. So
does an earlier month without a number in either release, if no month with numbers shows
a difference of `least_difference` and g is not ruled out otherwise. One second release
that cannot be used (in two tables, say) makes every `closes` record a fault. Leave the
second releases out of the published CSV: if it names both `north-jan` and
`north-jan-wide`, the record of `north-jan-wide` is "could not evaluate", as there is no
`north-jan-wide-wide`.

The report's CSV gets the column `g`, last, against the area of each row. Records,
messages and columns are otherwise the same with and without `closes`.

## One release over another at the same place

Two releases at the same place and time ride the same water. So where one adds alkalinity and
the other removes DIC, say, the ratio of their efficiencies should stay within what the
carbonate chemistry allows, and a ratio far from it says that something is wrong with one of
the two. `pair_ratios` divides the efficiency of one release by that of another, month by
month, from the monthly tables of one or more runs.

```yaml
name: pairs                           # the suite's name
limits: /absolute/path/to/limits.yaml # see below
pages:
  - title: One release over another
    check:
      call: ocean_metrics.cdr_lite_curves:pair_ratios
      args:
        curves: [/absolute/path/to/tables/run1_monthly.nc,
                 /absolute/path/to/tables/run2_monthly.nc]
        pairs: [[north-add, north-remove], [south-add, south-remove]]
        at: [1, 2]                    # months since the start
```

or from Python:

```python
from ocean_metrics.cdr_lite_curves import pair_ratios

result = pair_ratios(
    ["run1_monthly.nc", "run2_monthly.nc"], [["north-add", "north-remove"]], at=[1, 2]
)
```

A pair is `[release, other]`, by name, and its ratio is the efficiency of `release` over that
of `other`, at each month since their start as in
[`beside`](#beside-a-published-sources-curves). A release may be in several pairs. The two
must have the same `release_start` and `release_end` (to a second) and the same `lon` and
`lat` (to 0.01 degree).

| `id` | value |
|---|---|
| `cdr.pairs.read` | the number of pairs compared |
| `cdr.pairs.lowest.<months>.<start month>` | the smallest ratio of the pairs that start in that month, with its pair |
| `cdr.pairs.highest.<months>.<start month>` | the largest, with its pair |

The message of `lowest` and `highest` also gives the number of pairs and their median.
`<months>` is each of `at`, `<start month>` (`YYYY-MM`) each month in which releases of the
pairs start. Both records are `unevaluated` when any pair of the group cannot be compared at
that month: not yet due if the tables simply do not reach it, else a fault (the two are not
of one time and place, a number is lacking, or the efficiency of `other` is not above 0).
The message then ends with the lowest or highest of the pairs that could be compared. A pair
of which no table holds a release makes `cdr.pairs.read` a fault, and the groups are judged
without it; a start month whose pairs all lack a release in the tables has no `lowest` or
`highest`, and `read` names those pairs. When a table cannot be used, or no table holds both
releases of any pair, `(all)` stands in place of the start month.

No record that could be made has a level, so give each a limit, or it is `unevaluated`:

```yaml
checks:
  cdr.pairs.read:
    report: {below: 1}
    basis: "made-up numbers"
  cdr.pairs.lowest.*:
    report: {below: 0.5}
    basis: "made-up numbers"
  cdr.pairs.highest.*:
    report: {above: 1.5}
    basis: "made-up numbers"
```

The report's CSV has a row for each pair of one time and place, and each month at which both
have an efficiency and a `bound` and the efficiency of `other` is above 0. Its columns are
`release`, `other`, `lon`, `lat`, `release_start` (these three of `release`),
`months_since_start`, `month`, `efficiency`, `other_efficiency`, `bound`, `other_bound` and
`ratio`.
