from typing import TypeVar

import polars as pl


FrameT = TypeVar("FrameT", pl.DataFrame, pl.LazyFrame)


def collect_like(query: pl.LazyFrame, frame: FrameT) -> FrameT:
    """Collect the result if the caller supplied an eager frame."""
    if isinstance(frame, pl.DataFrame):
        return query.collect()
    return query
