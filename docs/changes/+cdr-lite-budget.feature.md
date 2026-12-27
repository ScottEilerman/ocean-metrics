`ocean_metrics.cdr_lite_budget:closure` checks, for every tracer of a CDR-Lite run, that what was added and taken from the air equals what the domain gained plus what left through the open boundaries (`_uscl`).
* With `wrong_sign=True` it also reports how much of each release's tracer has the sign opposite to that of the amount added, in the whole domain (`cdr_lite.wrong_sign.<release>`) and in the top layer (`cdr_lite.wrong_sign_surface.<release>`).
* `ocean_metrics.cdr_lite:sensitivities` checks the `_cdrgas` sensitivities a run will read: unusable cells, cells outside ranges you give, and the extremes.
* Neither ships limits.
