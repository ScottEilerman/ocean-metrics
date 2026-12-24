New `check:` page function `ocean_metrics.tide_checks.tides_at_gauges` compares the tides in a run's hourly sea level with the published constants of a list of tide gauges.
* It gives one relative error and one amplitude ratio per chosen constituent, over all judged gauges and per region, for a site's limits file to judge, with a table and a figure of every gauge.
* It gives the pooled numbers a second time without the judged gauge that has the largest share of the error, for information unless they get a limit, so that a verdict that hangs on one gauge is seen. The table has every judged gauge's share.
* `leave_out` names gauges that are never judged, nor any gauge close to them, so that several runs can be read on the same gauges.
* A record that is too short (cause `not_due`) or has gaps (cause `fault`) is `unevaluated`, with the reason; a fault at one gauge leaves the others judged.
* The number of judged gauges needs a limit too, so a gauge that drops out of the list does not go unseen.
* `ocean_metrics.tide_checks.gauge_list` lists, from the grid alone, which gauges are judged, reported or left out, and why. See "Tides at gauges" in the checks guide.
