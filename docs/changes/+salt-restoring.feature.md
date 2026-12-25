New `check:` page function `ocean_metrics.region_checks:salt_restoring`: how much fresh water a run's salinity restoring puts into a region, by month and year.
* `salt_restoring.month` and `salt_restoring.year` are in m/yr, positive where the restoring adds fresh water, for your limits file to judge.
* The target is the `sss` of the forcing files; the message also gives the size of the flux over the region's cells, which does not cancel between them.
