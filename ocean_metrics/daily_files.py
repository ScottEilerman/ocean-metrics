"""Join a gridded product's daily netCDF files into one file, the stored numbers copied.

Products such as NOAA NCEI's daily OISST come as one packed file a day. In some of them
the HDF5 fill value is not the declared ``_FillValue``, so a kerchunk reference reads
land as a number. :func:`join_daily_files` writes one local file of one variable whose
integers, ``_FillValue``, scale and offset are those of the daily files.

``python -m ocean_metrics.daily_files`` does the same from a shell, and can also write a
catalog with one entry for the file.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import uuid
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np

#: The attributes that say what a stored number means: every file must have the same ones.
_PACKING = (
    "_FillValue",
    "missing_value",
    "scale_factor",
    "add_offset",
    "_Unsigned",
    "valid_min",
    "valid_max",
    "valid_range",
    "units",
)
#: The variable's attributes that say what it is; they too must be the same in every file.
_MEANING = ("standard_name", "long_name", "cell_methods")
_CALENDARS = ("standard", "gregorian", "proleptic_gregorian")
#: How many days an error about missing or doubled days names.
_NAMED = 5


def join_daily_files(
    folders: str | Path | Sequence[str | Path],
    out: str | Path,
    *,
    variable: str,
    first: str | date,
    last: str | date,
    pattern: str = "*.nc",
) -> Path:
    """Write ``variable`` of the daily files of ``first`` to ``last`` to the file ``out``.

    A file's day is that of its own time variable, never of its name. Every day from
    ``first`` to ``last`` must be in exactly one file; files of other days are left out.
    The stored numbers are copied as they are, with the variable's type and attributes,
    so missing cells stay missing; the time is written as float64. Only the variable and
    its coordinates are written, compressed, one day to a chunk, with an unlimited time
    dimension.

    Parameters
    ----------
    folders
        A folder of daily files, or several.
    out
        The file to write. It must not exist; its folder must.
    variable
        The variable to join, one record to a file.
    first, last
        The first and last day, as dates or ``"YYYY-MM-DD"``.
    pattern
        Which files of each folder are daily files.

    Returns
    -------
    pathlib.Path
        ``out``.

    Raises
    ------
    FileExistsError
        ``out`` exists.
    FileNotFoundError
        A folder of daily files, or the folder of ``out``, does not exist.
    OSError
        ``out`` cannot be written, as on a full disk.
    ValueError
        A day is missing or doubled; a file has no such variable, not exactly one record,
        or cannot be read; or a file differs from the first day's in its title, or in
        the variable's type, packing, fill, units, names, cell methods, dimensions or
        coordinates, or in the time's units, calendar or packing.

    Notes
    -----
    An error leaves no file behind. A run that is killed leaves its temporary file,
    ``<out>.<letters>.part``, which can be deleted.
    """
    return _join(
        folders,
        out,
        variable=variable,
        first=first,
        last=last,
        pattern=pattern,
    )[0]


def _join(folders, out, *, variable, first, last, pattern) -> tuple[Path, int, int]:
    """As :func:`join_daily_files`; also return the days joined and files left out."""
    out = Path(out).expanduser()
    _require_new(out)
    if not out.parent.is_dir():
        raise FileNotFoundError(f"no folder {str(out.parent)!r} to write {out.name} in")
    first, last = _as_day(first), _as_day(last)
    if first > last:
        raise ValueError(f"the first day, {first}, is after the last, {last}")
    if isinstance(folders, (str, Path)):
        folders = [folders]
    files = []
    for folder in (Path(f).expanduser() for f in folders):
        if not folder.is_dir():
            raise FileNotFoundError(f"no folder {str(folder)!r}")
        found = sorted(folder.glob(pattern))
        if not found:
            raise ValueError(f"no file in {str(folder)!r} matches {pattern!r}")
        files += found
    if not files:
        raise ValueError("no folder of daily files was given")
    days, left_out = _one_file_a_day(files, variable, first, last)

    part = out.with_name(f"{out.name}.{uuid.uuid4().hex}.part")
    try:
        import netCDF4

        with netCDF4.Dataset(part, "w", clobber=False) as joined:
            reference = None
            for i, (day, path) in enumerate(days):
                one = _read_day(path, variable)
                if reference is None:
                    reference = {k: v for k, v in one.items() if k != "data"}
                    _define(joined, one, variable, days)
                else:
                    _require_same(reference, one, path, days[0][1])
                joined[one["time_name"]][i] = one["time"]
                index = [slice(None)] * one["data"].ndim
                index[one["time_axis"]] = slice(i, i + 1)
                joined[variable][tuple(index)] = one["data"]
                del one  # one day in memory at a time
        _require_new(out)  # a rename would replace a file made in the meantime
        os.rename(part, out)
    except FileExistsError:
        raise
    except (OSError, RuntimeError) as exc:
        # reading errors are ValueError by now; netCDF4 does not name the file
        raise OSError(f"cannot write {str(out)!r}: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)  # already renamed if all went well
    return out, len(days), left_out


def _require_new(path: Path) -> None:
    """Raise if anything, a broken link too, is at ``path``."""
    if os.path.lexists(path):
        raise FileExistsError(f"{str(path)!r} exists; nothing is overwritten")


def _as_day(value: str | date) -> date:
    if isinstance(value, str):
        return date.fromisoformat(value)
    return date(value.year, value.month, value.day)


@contextlib.contextmanager
def _reading(path: Path):
    """Open a daily file to read its stored numbers; a read error names the file."""
    import netCDF4

    from ocean_metrics.build import _require_whole

    # a truncated netCDF-3 file opens and reads as zeros
    _require_whole(path, "daily file")
    try:
        with netCDF4.Dataset(path) as nc:
            yield nc
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"daily file {str(path)!r} cannot be read: {exc}") from exc


def _time_of(nc, path: Path, variable: str):
    """Return ``variable``'s time coordinate, checking the file holds one record of it."""
    if variable not in nc.variables:
        raise ValueError(f"daily file {str(path)!r} has no variable {variable!r}")
    names = [
        d
        for d in nc[variable].dimensions
        if d in nc.variables and " since " in str(getattr(nc[d], "units", ""))
    ]
    if len(names) != 1:
        raise ValueError(
            f"daily file {str(path)!r}: {variable!r} needs one dimension with a time "
            f"coordinate (units '... since ...'), and has {len(names)}"
        )
    time = nc[names[0]]
    if time.dimensions != (names[0],) or time.size != 1:
        raise ValueError(
            f"daily file {str(path)!r} holds {time.size} records of {variable!r}, not 1"
        )
    return time


def _day_of(path: Path, variable: str) -> date:
    """Return the day of the one record of a daily file, from its time variable."""
    import netCDF4

    with _reading(path) as nc:
        time = _time_of(nc, path, variable)
        value = np.ma.filled(np.ma.asarray(time[:], dtype="f8"), np.nan)[0]
        units = time.units
        calendar = getattr(time, "calendar", "standard")
    if not np.isfinite(value):
        raise ValueError(f"daily file {str(path)!r} has no value of its time")
    if calendar.lower() not in _CALENDARS:
        raise ValueError(
            f"daily file {str(path)!r}: calendar {calendar!r} is not one of {_CALENDARS}"
        )
    try:
        when = netCDF4.num2date(value, units, calendar)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"daily file {str(path)!r}: time {units!r}: {exc}") from exc
    return date(when.year, when.month, when.day)


def _one_file_a_day(files, variable, first, last):
    """Return ``[(day, file)]`` of ``first`` to ``last`` and how many files are left out."""
    by_day: dict[date, list[Path]] = {}
    left_out = 0
    for path in files:
        day = _day_of(path, variable)
        if first <= day <= last:
            by_day.setdefault(day, []).append(path)
        else:
            left_out += 1
    wanted = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    missing = [d for d in wanted if d not in by_day]
    doubled = [d for d in wanted if len(by_day.get(d, ())) > 1]
    wrong = []
    if missing:
        named = ", ".join(str(d) for d in missing[:_NAMED])
        more = ", ..." if len(missing) > _NAMED else ""
        wrong.append(f"no file has {len(missing)} of the days: {named}{more}")
    if doubled:
        named = "; ".join(
            f"{d} ({', '.join(str(p) for p in by_day[d])})" for d in doubled[:_NAMED]
        )
        more = "; ..." if len(doubled) > _NAMED else ""
        wrong.append(
            f"more than one file has {len(doubled)} of the days: {named}{more}"
        )
    if wrong:
        raise ValueError(f"{first} to {last}: " + "; and ".join(wrong))
    return [(d, by_day[d][0]) for d in wanted], left_out


def _attributes(var) -> dict:
    return {name: var.getncattr(name) for name in var.ncattrs()}


def _stored(var) -> np.ndarray:
    var.set_auto_maskandscale(False)
    var.set_auto_chartostring(False)
    return var[...]


def _type(var) -> str:
    """Return the variable's type without its byte order, which the values do not need."""
    return np.dtype(var.dtype).str[1:]


def _read_day(path: Path, variable: str) -> dict:
    """Return one daily file's record and everything the files must agree in."""
    with _reading(path) as nc:
        time = _time_of(nc, path, variable)
        var = nc[variable]
        attrs = _attributes(var)
        auxiliary = str(attrs.get("coordinates", "")).split()
        absent = [n for n in auxiliary if n not in nc.variables]
        if absent:
            raise ValueError(
                f"daily file {str(path)!r} has no {absent}, which {variable!r} names "
                "as coordinates"
            )
        coords = {}
        for name in [*var.dimensions, *auxiliary]:
            if name == time.name or name not in nc.variables:
                continue
            coord = nc[name]
            if time.name in coord.dimensions:
                raise ValueError(
                    f"daily file {str(path)!r}: coordinate {name!r} changes in time, "
                    "which is not supported"
                )
            coords[name] = {
                "dimensions": coord.dimensions,
                "dtype": coord.dtype,
                "attrs": _attributes(coord),
                "values": _stored(coord),
            }
        sizes = {
            d: len(nc.dimensions[d])
            for v in (var, *(nc[n] for n in coords))
            for d in v.dimensions
        }
        return {
            "variable_type": _type(var),
            "dtype": var.dtype,
            "dimensions": var.dimensions,
            "attrs": attrs,
            "data": _stored(var),
            "coords": coords,
            "sizes": sizes,
            "title": getattr(nc, "title", None),
            "time_name": time.name,
            "time_axis": var.dimensions.index(time.name),
            "time_attrs": _attributes(time),
            "time": _stored(time)[0],
        }


def _equal(a, b) -> bool:
    """Whether two attributes or arrays are the same, a NaN equal to a NaN."""
    if a is None or b is None:
        return a is b
    a, b = np.asarray(a), np.asarray(b)
    numbers = a.dtype.kind in "fc" and b.dtype.kind in "fc"
    return np.array_equal(a, b, equal_nan=numbers)


def _require_same(reference: dict, one: dict, path: Path, first_path: Path) -> None:
    """Raise naming ``path`` and what differs from the first day's file."""

    def differs(what):
        raise ValueError(
            f"daily file {str(path)!r} differs from {str(first_path)!r} in {what}"
        )

    if not _equal(one["title"], reference["title"]):
        differs(f"the title: {one['title']!r}, not {reference['title']!r}")
    if one["variable_type"] != reference["variable_type"]:
        differs("the variable's type")
    if (one["dimensions"], one["sizes"]) != (
        reference["dimensions"],
        reference["sizes"],
    ):
        differs("the dimensions")
    for name in (*_PACKING, *_MEANING):
        if not _equal(one["attrs"].get(name), reference["attrs"].get(name)):
            differs(f"the variable's {name}")
    if one["coords"].keys() != reference["coords"].keys():
        differs("which coordinates it has")
    for name, coord in one["coords"].items():
        other = reference["coords"][name]
        if coord["dimensions"] != other["dimensions"]:
            differs(f"the dimensions of {name!r}")
        if not _equal(coord["values"], other["values"]):
            differs(f"the values of {name!r}")
        for key in (*_PACKING, "positive"):
            if not _equal(coord["attrs"].get(key), other["attrs"].get(key)):
                differs(f"the {key} of {name!r}")
    for name in (*_PACKING, "calendar"):
        if not _equal(one["time_attrs"].get(name), reference["time_attrs"].get(name)):
            differs(f"the time's {name}")


def _define(joined, one: dict, variable: str, days: list) -> None:
    """Make the joined file's dimensions and variables, and write its coordinates."""
    time_name = one["time_name"]
    for name, size in one["sizes"].items():
        joined.createDimension(name, None if name == time_name else size)

    def create(name, dtype, dimensions, attrs, **kwargs):
        attrs = dict(attrs)
        fill = attrs.pop("_FillValue", None)
        if dimensions:
            kwargs.update(zlib=True, complevel=4)
        if isinstance(dtype, np.dtype):
            dtype = dtype.newbyteorder("=")
        var = joined.createVariable(name, dtype, dimensions, fill_value=fill, **kwargs)
        var.set_auto_maskandscale(False)
        var.set_auto_chartostring(False)
        var.setncatts(attrs)
        return var

    # a product may change the type from one year to the next
    create(time_name, "f8", (time_name,), one["time_attrs"])
    for name, coord in one["coords"].items():
        var = create(name, coord["dtype"], coord["dimensions"], coord["attrs"])
        var[...] = coord["values"]
    create(
        variable,
        one["dtype"],
        one["dimensions"],
        one["attrs"],
        chunksizes=[
            1 if d == time_name else one["sizes"][d] for d in one["dimensions"]
        ],
    )
    if one["title"] is not None:
        joined.title = one["title"]
    joined.source_files = (
        f"{variable} copied as stored from {len(days)} daily files, "
        f"{days[0][0]} to {days[-1][0]}"
    )


def _write_catalog(path: Path, name: str, data: Path, variable: str, args) -> None:
    """Write a catalog at ``path`` with the one entry ``name`` for the file ``data``."""
    from ocean_metrics import build

    metadata = {}
    if args.standard_name:
        metadata["standard_names"] = {variable: args.standard_name}
    if args.title:
        metadata["title"] = args.title
    catalog = build.new_catalog(**({"title": args.title} if args.title else {}))
    # both print a summary of their own, and the command prints one line
    with contextlib.redirect_stdout(io.StringIO()):
        build.add_source(catalog, name, str(data), name_map=None, **metadata)
        # a source that cannot be opened is kept with a warning only
        if "T" not in (catalog[name].metadata.get("axes") or {}):
            raise ValueError(
                f"no catalog written: {str(data)!r} does not read as a time series"
            )
        _require_new(path)  # it may have been made while the files were joined
        try:
            build.save(catalog, path)
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def main(argv: Sequence[str] | None = None) -> int:
    """Join the daily files, write the catalog if asked, and return the exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m ocean_metrics.daily_files",
        description="Join a gridded product's daily netCDF files into one file, the "
        "stored numbers copied, and write its catalog entry.",
        epilog="Exit status: 0 written; 2 not written, with the reason on standard error.",
    )
    parser.add_argument("folders", nargs="+", metavar="FOLDER", help="daily files")
    parser.add_argument("--variable", required=True, help="the variable to join")
    parser.add_argument("--first", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--last", required=True, help="last day, YYYY-MM-DD")
    parser.add_argument(
        "--out", required=True, help="the file to write (new); a .nc with --catalog"
    )
    parser.add_argument(
        "--pattern", default="*.nc", help="daily files in each folder (default: *.nc)"
    )
    parser.add_argument("--catalog", help="catalog to write (new), a .yaml")
    parser.add_argument("--name", help="the catalog's entry for the file")
    parser.add_argument("--title", help="title of the entry and the catalog")
    parser.add_argument("--standard-name", help="the variable's CF standard name")
    args = parser.parse_args(argv)
    if bool(args.catalog) != bool(args.name):
        parser.error("--catalog and --name go together")
    if not args.catalog and (args.title or args.standard_name):
        parser.error("--title and --standard-name need --catalog and --name")
    # discovery finds only .yaml catalogs, and the suffix picks the entry's reader
    if args.catalog and Path(args.catalog).suffix != ".yaml":
        parser.error(f"--catalog must end in .yaml, not {args.catalog!r}")
    if args.catalog and Path(args.out).suffix != ".nc":
        parser.error(f"--out must end in .nc for a catalog, not {args.out!r}")

    try:
        catalog = None
        if args.catalog:
            from ocean_metrics.build import _validate_catalog_name

            catalog = Path(args.catalog).expanduser()
            _require_new(catalog)
            _validate_catalog_name(catalog.stem, catalog)
        out, days, left_out = _join(
            args.folders,
            args.out,
            variable=args.variable,
            first=args.first,
            last=args.last,
            pattern=args.pattern,
        )
        if catalog is not None:
            written = False
            try:
                _write_catalog(catalog, args.name, out, args.variable, args)
                written = True
            finally:
                if not written:  # this call made it; a catalog is not ours to take
                    out.unlink(missing_ok=True)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"{out}: {days} days, {_as_day(args.first)} to {_as_day(args.last)}, "
        f"{left_out} files left out"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
