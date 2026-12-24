`python -m ocean_metrics.cdr_lite` writes a table of the CDR efficiency of every release of a CDR-Lite run against time since it began, from the run's `_cdrtrc` files, its grid and its CDR forcing file; a suite calls `ocean_metrics.cdr_lite:efficiency` on a `check:` page.
* The table (netCDF and CSV) holds the extra CO2 uptake, the amount added as the forcing file gives it, their ratio, the tracers still in the domain, and what left the domain as a residual. A release that cannot be evaluated says why and is `unevaluated`.
* `ocean_metrics.cdr_lite:output_files` checks that a run's `_cdrtrc` or `_cdrgas` files are present, finite and complete in time.
* No limits ship for the `cdr_files.*` and `cdr.efficiency` records: `examples/limits-cdr-lite.yaml` is a file to start from.
