New `check:` page function `ocean_metrics.region_checks:surface_monthly`: a surface field of a run, such as pCO2, against a monthly gridded product, by region and month.
* `surface_monthly.bias` is model minus product, for your limits file to judge; `surface_monthly.change` is the model's change since its first day.
* A dry-air mole fraction (`ppmv`) is converted to a partial pressure with the water vapor pressure from the model's temperature and salinity (`vapor_source`).
