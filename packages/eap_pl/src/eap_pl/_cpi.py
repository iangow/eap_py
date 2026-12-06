"""Monthly US consumer prices from FRED."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import polars as pl


def _read_cpi(source: bytes | Path) -> pl.DataFrame:
    return pl.read_csv(
        source, schema_overrides={"observation_date": pl.Date, "CPIAUCNS": pl.Float64}
    ).select(month="observation_date", cpi="CPIAUCNS")


def get_cpi(path: str | Path = "data/cpi-aucns.csv") -> pl.DataFrame:
    """Read the monthly all-items CPI-U, downloading the book sample if needed.

    Args:
        path: Local FRED CSV. If absent, download CPIAUCNS from December
            1925 through December 2012 and save the original CSV here.

    Returns:
        (polars.DataFrame): Month-start dates (`month`) and the unadjusted
            CPI-U index (`cpi`, 1982–84 = 100).
    """
    path = Path(path).expanduser()
    if path.is_file():
        return _read_cpi(path)

    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS"
        "&cosd=1925-12-01&coed=2012-12-01"
    )
    with urlopen(url, timeout=30) as response:
        contents = response.read()
    cpi = _read_cpi(contents)
    months = pl.date_range(date(1925, 12, 1), date(2012, 12, 1), "1mo", eager=True)
    if not cpi["month"].equals(months) or not cpi["cpi"].is_finite().fill_null(False).all():
        raise ValueError("Expected one CPI observation per month, December 1925–December 2012.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_bytes(contents)
        staged.replace(path)
    return cpi
