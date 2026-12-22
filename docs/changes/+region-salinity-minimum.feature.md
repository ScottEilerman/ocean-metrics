New `check:` page function `ocean_metrics.region_checks.salinity_minimum` finds the lowest salinity of the region a mask file selects, for example around a river's mouth.
* It gives `salinity.min_surface` (the top layer) and `salinity.min` (all layers), each with the cell and the record it was found in.
* No limits ship for them; a site's limits file supplies them.
