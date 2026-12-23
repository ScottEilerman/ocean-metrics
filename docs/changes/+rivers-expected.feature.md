New `check:` page function `ocean_metrics.river_checks.rivers_expected` compares a river-forcing file made by roms-tools with a list of the rivers that were meant.
* For each listed river it gives its mean flow over the listed discharge (0 for a river that is not there), the distance to its farthest cell, and how far its tracers are from listed concentrations, month by month.
* It gives the largest flow into one cell, the largest river that is not in the list, and the largest one in areas where hardly any water may enter. A site's limits file judges all of these.
* With the argument `stations`, the file of the river dataset, the expected flow of a river is that of the dataset's stations near it in the check's window, so one list serves any year. Factors that stations were scaled by on purpose are part of the list.
* It goes by grid cell and not by river name, since roms-tools merges the stations that share a cell. Its table has every river cell.
* A file whose time axis is a climatology or does not cover the window, a missing file or variable, and a negative or non-finite flow are `unevaluated` (cause `fault`), never a pass.
* `ocean_metrics.river_checks.stations_adjusted` lists the stations that roms-tools' `station_adjustments` changed, with their flow before and after. See "The rivers that were meant" in the checks guide.
