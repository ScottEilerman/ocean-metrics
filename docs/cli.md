# Command line

Three commands are installed with the package. `ocean-metrics-run` runs a suite,
`ocean-metrics-suite` starts a suite from a template and checks a suite's calls, and
`ocean-metrics-checks` works with the `checks.json` files of runs. All accept `--help`.

## `ocean-metrics-run`

A **suite** is a YAML file that lists pages (comparisons, fields, summaries, run-health
checks, tables) and how to draw them. `ocean-metrics-run` draws every page, writes the
PNGs and a `report.pdf`, and prints a summary of what worked and what did not. The suite
format is described in {doc}`guide/suites`.

```bash
ocean-metrics-run my-suite.yaml                 # draw everything
ocean-metrics-run my-suite.yaml --list          # print the pages and exit
ocean-metrics-run my-suite.yaml --smoke         # quick test on a few time steps
ocean-metrics-run my-suite.yaml --only "Mixed layer*"   # one section or page
```

```{program-output} ocean-metrics-run --help
```

A few of the options deserve a note:

- `--smoke [N]` reads only the first and last `N` time steps of the model on every
  `--smoke-stride`-th cell, so the whole suite runs in minutes. It writes to its own
  `<name>-smoke/` folder and its own cache, so it never touches the real results. Put
  the count straight after the flag (`--smoke 3`) and the suite path before it.
- `--self-check` draws every comparison page against itself. Any bias or error between
  the identical lanes means a bug in the pipeline, not in the model.
- `--only GLOB` can be repeated and writes to `<name>-only-<glob>/`.
- `--strict` counts a layout warning (such as cramped maps) as a problem, so it shows in
  the exit code.

The exit code says how the run went, so a scheduled job can react to it:

| code | meaning |
|---|---|
| `0` | every page drew and nothing was flagged |
| `1` | no page drew |
| `2` | the suite could not be run (for example, an error in the YAML) |
| `3` | some pages were skipped, or drew but were flagged |
| `4` | a page failed, or a self-check found a bug in the pipeline |

## `ocean-metrics-suite`

Writes a starting suite for a [C-Star](https://github.com/CWorthy-ocean/C-Star) run. It
finds the restart files, history files and grid in the run folder and fills in the
setup block of a template, leaving the rest of the template (pages and comments) as it
is. Guesses it could not settle are written as `# TODO check` comments.

```bash
ocean-metrics-suite new mid-run-check --run /path/to/run --name my_run \
    --output-dir /path/to/reports
```

```{program-output} ocean-metrics-suite new --help
```

The templates are `mid-run-check` and `input-check`. The two other shipped suites
(`final-report`, `model-comparison`) are copied and edited by hand.

`check-calls` looks, before a run, whether a suite's `check:` pages call their functions
rightly: see {doc}`guide/suites` (The `check:` page).

```bash
ocean-metrics-suite check-calls my-suite.yaml
```

```{program-output} ocean-metrics-suite check-calls --help
```

## `ocean-metrics-checks`

`compare` says whether two `checks.json` files, or two sets of them, hold the same records:
see {doc}`guide/checks` (Comparing two checks files) for how records are matched and what
the exit codes mean.

```bash
ocean-metrics-checks compare old/checks.json new/checks.json --rtol 1e-9
```

```{program-output} ocean-metrics-checks compare --help
```

The same as `python -m ocean_metrics.checks_compare`.
