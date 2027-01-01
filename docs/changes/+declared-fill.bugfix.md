A kerchunk reference of netCDF-4 files now reads a variable's declared `_FillValue` as missing where the file stores a different HDF5 fill value (it read as a number before); make such a reference again.
* Cells in which that HDF5 fill value was written now read as numbers, as they do when the file is opened directly. Chunks that were never written still read as missing.
* `make_kerchunk` warns when the files it joins do not share one missing value: a reference holds one per variable, the first file's.
* A reference that `ensure_catalog` or a forcing entry would reuse is made again once you delete its `.sources.json` file (for `ensure_catalog`, the one beside the catalog).
* Results cached from the old reference are still used (pass `refresh=True` or clear the cache), except where `ensure_catalog` rebuilds, which clears it.
