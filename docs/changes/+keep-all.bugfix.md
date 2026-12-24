A `refresh:` source with `keep: all` lost a file whose only record another file repeats; it now keeps every record.
* Such a source now holds the repeated times, so a check that needs increasing times stops on it; leave out `keep: all` where the repeats are not wanted.
