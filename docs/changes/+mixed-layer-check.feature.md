New `check:` page function `ocean_metrics.mixed_layer_checks.mixed_layer` sets the mixed layer of a run's daily temperature and salinity against a monthly climatology, by region and month.
* `mixed_layer.ratio` is the model's mean over the climatology's, for your limits file to judge; a second climatology field and a reanalysis can be reported beside it.
* Cells more than a tenth of whose column-days are mixed to the bottom are left out, a table gives the counts and shares, and `mixed_layer.ratio_lower_bound` includes those cells.
