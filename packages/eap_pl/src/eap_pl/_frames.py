from collections.abc import Callable
from typing import TypeVar

import polars as pl


FrameT = TypeVar("FrameT", pl.DataFrame, pl.LazyFrame)


def as_eager(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Collect a lazy query or reuse a DataFrame already held in memory.

    Args:
        frame: The table needed for an operation such as a regression fit.

    Returns:
        (polars.DataFrame): The observations in `frame`.
    """
    return frame.collect() if isinstance(frame, pl.LazyFrame) else frame


def frame_like(frame: pl.DataFrame | pl.LazyFrame, primary: FrameT) -> FrameT:
    """Give a join input or result the same frame type as the primary table.

    Args:
        frame (polars.DataFrame or polars.LazyFrame): Table to adapt.
        primary (polars.DataFrame or polars.LazyFrame): Table whose type to follow.

    Returns:
        (polars.DataFrame or polars.LazyFrame): The rows of `frame` in the type of `primary`.
    """
    if isinstance(primary, pl.LazyFrame):
        return frame.lazy()
    return as_eager(frame)


def map_frame(
    frame: FrameT, function: Callable[[pl.DataFrame], pl.DataFrame], schema: dict,
) -> FrameT:
    """Run an eager estimator on the whole table, at collection for a lazy input."""
    if isinstance(frame, pl.DataFrame):
        return function(frame)
    return frame.map_batches(
        function, schema=schema, streamable=False, predicate_pushdown=False,
        projection_pushdown=False, slice_pushdown=False,
    )
