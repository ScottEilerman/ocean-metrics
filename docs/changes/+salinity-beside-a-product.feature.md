New `check:` page function `ocean_metrics.region_checks.salinity_beside` sets a region's monthly change of mean salinity beside the same change in a gridded daily product, such as the one the model started from.
* For each month it gives `salinity.change`, `salinity.reference_change` and `salinity.change_beside` (model minus reference), and `salinity.change_beside_sum`, the difference since the first day, which your limits judge.
* It takes a region table (not a mask file) and a catalog source with `sea_water_salinity` on depth.
