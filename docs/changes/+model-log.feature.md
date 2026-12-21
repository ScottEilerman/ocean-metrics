`python -m ocean_metrics.model_log LOG` says from its log whether a UCLA-ROMS or roms-marbl-gpu run failed; a suite calls `ocean_metrics.model_log:failure_lines` on a `check:` page.
* The exit status is 0 for a finished run with no failure line, 4 for a failed one, and 3 when the log cannot tell (missing, empty, cut short, or still being written).
