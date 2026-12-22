New `check:` page functions: `ocean_metrics.region_checks` checks a run's salinity and SST over the region a mask file selects, and `ocean_metrics.run_health:log_pattern` counts the lines of a log that match a pattern.
* `region_checks.salinity` gives `salinity.level`, `salinity.rise` (over the last month of the source) and `salinity.drift_year`, from the region's volume-weighted mean salinity.
* `region_checks.sst` gives `sst.bias`, `sst.rmse` per calendar month, and `sst.error_two_months`, against a daily gridded SST source. One with no records fails the page.
* `run_health.log_pattern` gives `health.log_pattern`, the count of lines matching any pattern and none of the exclusions. A log that is empty or blank fails the page.
* No limits ship for these; a site's limits file supplies them.
