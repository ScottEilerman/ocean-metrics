`ocean_metrics.model_log:limiter_report` judges, on a `check:` page, the daily report of roms-marbl-gpu's positivity limiter (`posdef_report`) by tracer and by day.
* It gives each tracer's most limited cell-steps in a day, smallest factor and total amount withheld, and says which days have no complete report.
* No limits ship: give `limiter.cells` and `limiter.min_factor` their own in your limits file.
