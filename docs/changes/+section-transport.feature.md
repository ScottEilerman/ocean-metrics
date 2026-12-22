New `check:` page function `ocean_metrics.section_checks.section_transport` gives the 30-day mean outflow through a strait below a depth, and the salinity of what leaves and enters it.
* It gives `section.deep_outflow`, `section.outflow_salinity`, `section.outflow_minus_inflow_salinity` and `section.inflow_salinity`.
* They are `unevaluated`, with the reason, when they cannot be computed: for example, a day is missing from either stream, the end points are not on one line of the grid, or, with the optional `restart` source, a stream does not end at the run's last restart. A gap in the days has the cause `fault`; a run that, by its restarts, is younger than 30 days has `not_due`.
* No limits ship for them; a site's limits file supplies them.
