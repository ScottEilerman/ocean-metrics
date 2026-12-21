`python -m ocean_metrics.model_log LOG` says from its log whether a UCLA-ROMS or roms-marbl-gpu run failed; a suite calls `ocean_metrics.model_log:failure_lines` on a `check:` page.
* The exit status is 0 when the time loop ended and no line reports a failure, 4 for a failed run, and 3 when the log cannot tell (missing, empty, or it stops before the time loop ended).
