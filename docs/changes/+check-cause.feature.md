An `unevaluated` check record can now say why it has no verdict, in a new `cause`, so a workflow that gates on the checks can tell "not yet" from "could not read".
* `not_due`: the files were read, and the check needs more records, segments, or time than exist so far, such as a sudden-step check on fewer than four restarts.
* `fault`: the files are missing, empty, unreadable, or without usable records, or the check itself failed.
* A suite whose `refresh:` finds no file for a glob, or leaves out an empty or truncated file, now adds a `refresh.files` record with the cause `fault`, also when it has no check page. Before, only the log said so.
