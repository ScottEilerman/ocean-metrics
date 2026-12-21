The error for an observation source with an unusable time axis (`region_checks.sst`) now says what is wrong with the axis, such as missing units or units that name no date.
* Reading a source whose catalog entry states its dates, but whose time axis cannot be decoded, now warns with the same reason. A remote server that fails while sending a file's attributes leaves such an axis; run again.
