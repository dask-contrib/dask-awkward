from __future__ import annotations

import awkward as ak
import numpy as np
import pytest

import dask_awkward as dak

hist = pytest.importorskip("hist")
pytest.importorskip("hist.dask")

x = ak.Array([[1.0, 2.0], [], [3.0], [4.0, 5.0, 6.0]])
weight = ak.Array([1.0, 2.0, 3.0, 4.0])


def test_fill_flattened():
    dx = dak.from_awkward(x, 2)
    dweight = dak.from_awkward(weight, 2)

    expected = hist.Hist.new.Reg(10, 0, 10).Weight().fill_flattened(x, weight=weight)
    result = (
        hist.dask.Hist.new.Reg(10, 0, 10).Weight().fill_flattened(dx, weight=dweight)
    )
    assert np.array_equal(result.compute().view(flow=True), expected.view(flow=True))


def test_fill_flattened_record():
    array = ak.zip({"x": x, "y": x + 1})
    darray = dak.from_awkward(array, 2)

    def new(module):
        return module.Hist.new.Reg(10, 0, 10, name="x").Reg(5, 0, 10, name="y").Double()

    expected = new(hist).fill_flattened(array)
    result = new(hist.dask).fill_flattened(darray)
    assert np.array_equal(result.compute().view(flow=True), expected.view(flow=True))


def test_fill_flattened_nested_record_raises():
    darray = dak.from_awkward(ak.Array([{"x": {"y": 1.0}}, {"x": {"y": 2.0}}]), 1)
    with pytest.raises(ValueError, match="structure"):
        hist.dask.Hist.new.Reg(10, 0, 10, name="x").Double().fill_flattened(darray)
