"""
Provide native support for dask-awkward Arrays in Hist via `Hist.fill_flattened`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import dask_awkward as dak

if TYPE_CHECKING:
    from dask_awkward.lib.core import Array


def unpack(array: Array) -> dict[str, Array] | None:
    if not array.fields:
        return None
    return dict(zip(array.fields, dak.unzip(array)))


def broadcast_and_flatten(args: Sequence[Array]) -> tuple[Array, ...]:
    arrays = dak.broadcast_arrays(*args)
    if any(x.fields for x in arrays):
        raise ValueError("cannot broadcast-and-flatten array with structure (fields)")
    return tuple(dak.flatten(x, axis=None) for x in arrays)
