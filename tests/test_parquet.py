from __future__ import annotations

import pathlib

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("requests")
pytest.importorskip("aiohttp")

import awkward as ak
import dask
import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.dataset as pad

import dask_awkward as dak
from dask_awkward.lib.io.parquet import _metadata_file_from_data_files, to_parquet
from dask_awkward.lib.testutils import assert_eq

data = [[1, 2, 3], [4, None], None]
arr = pa.array(data)
ds = pa.Table.from_arrays([arr], names=["arr"])
fs = fsspec.filesystem("file")
sample = (
    "https://github.com/scikit-hep/awkward/raw/main/tests/"
    "samples/nullable-record-primitives-simple.parquet"
)
deep = ak.Array({"arr": [{"a": [1, 2, 3], "b": [3, 4, 5]}] * 4})
ds_deep = pa.Table.from_arrays(
    [ak.to_arrow(deep, extensionarray=False, list_to32=True)], names=["arr"]
)


@pytest.mark.parametrize("ignore_metadata", [True, False])
@pytest.mark.parametrize("scan_files", [True, False])
def test_remote_single(ignore_metadata, scan_files):
    arr = dak.from_parquet(
        sample, ignore_metadata=ignore_metadata, scan_files=scan_files
    )
    assert arr.compute().to_list() == [
        {"u4": None, "u8": 1},
        {"u4": None, "u8": 2},
        {"u4": None, "u8": 3},
        {"u4": None, "u8": 4},
        {"u4": None, "u8": 5},
    ]


@pytest.mark.parametrize("ignore_metadata", [True, False])
@pytest.mark.parametrize("scan_files", [True, False])
@pytest.mark.parametrize(
    "split_row_groups",
    [
        False,
        pytest.param(True, marks=pytest.mark.xfail(reason="same file used twice")),
    ],
)
def test_remote_double(ignore_metadata, scan_files, split_row_groups):
    arr = dak.from_parquet(
        [sample, sample],
        ignore_metadata=ignore_metadata,
        scan_files=scan_files,
        split_row_groups=split_row_groups,
    )
    assert arr.npartitions == 2
    assert (
        arr.compute().to_list()
        == [
            {"u4": None, "u8": 1},
            {"u4": None, "u8": 2},
            {"u4": None, "u8": 3},
            {"u4": None, "u8": 4},
            {"u4": None, "u8": 5},
        ]
        * 2
    )


@pytest.mark.parametrize("ignore_metadata", [True, False])
@pytest.mark.parametrize("scan_files", [True, False])
def test_dir_of_one_file(tmpdir, ignore_metadata, scan_files):
    pad.write_dataset(ds, tmpdir, format="parquet")
    arr = dak.from_parquet(
        tmpdir, ignore_metadata=ignore_metadata, scan_files=scan_files
    )
    assert arr["arr"].compute().to_list() == data


@pytest.mark.parametrize("ignore_metadata", [True, False])
@pytest.mark.parametrize("scan_files", [True, False])
def test_dir_of_one_file_metadata(tmpdir, ignore_metadata, scan_files):
    tmpdir = str(tmpdir)

    pad.write_dataset(ds, tmpdir, format="parquet")
    _metadata_file_from_data_files(["/".join([tmpdir, "part-0.parquet"])], fs, tmpdir)

    arr = dak.from_parquet(
        tmpdir, ignore_metadata=ignore_metadata, scan_files=scan_files
    )
    assert arr["arr"].compute().to_list() == data


@pytest.mark.parametrize("ignore_metadata", [True, False])
@pytest.mark.parametrize("scan_files", [True, False])
def test_dir_of_two_files(tmpdir, ignore_metadata, scan_files):
    tmpdir = str(tmpdir)
    paths = ["/".join([tmpdir, _]) for _ in ["part-0.parquet", "part-1.parquet"]]
    pad.write_dataset(ds, tmpdir, format="parquet")
    fs.cp(paths[0], paths[1])
    arr = dak.from_parquet(
        tmpdir, ignore_metadata=ignore_metadata, scan_files=scan_files
    )
    assert arr["arr"].compute().to_list() == data * 2


@pytest.mark.parametrize("ignore_metadata", [True, False])
@pytest.mark.parametrize("scan_files", [True, False])
def test_dir_of_two_files_metadata(tmpdir, ignore_metadata, scan_files):
    tmpdir = str(tmpdir)
    paths = ["/".join([tmpdir, _]) for _ in ["part-0.parquet", "part-1.parquet"]]
    pad.write_dataset(ds, tmpdir, format="parquet")
    fs.cp(paths[0], paths[1])
    _metadata_file_from_data_files(paths, fs, tmpdir)

    arr = dak.from_parquet(
        tmpdir, ignore_metadata=ignore_metadata, scan_files=scan_files
    )
    assert arr["arr"].compute().to_list() == data * 2


def test_columns(tmpdir):
    tmpdir = str(tmpdir)
    pad.write_dataset(ds_deep, tmpdir, format="parquet")
    arr = dak.from_parquet(tmpdir)
    arr2 = dak.from_parquet(tmpdir, columns=["arr.arr.a"])
    arr3 = dak.from_parquet(tmpdir, columns=["arr.arr.b"])

    assert arr.arr.arr.a.compute().tolist() == arr2.arr.arr.a.compute().tolist()
    assert arr.arr.arr.b.compute().tolist() == arr3.arr.arr.b.compute().tolist()

    assert arr.arr.arr.fields == ["a", "b"]
    assert arr2.arr.arr.fields == ["a"]
    assert arr3.arr.arr.fields == ["b"]


def test_write_simple(tmpdir):
    import os

    import pyarrow.parquet as pq

    tmpdir = str(tmpdir)
    arr = dak.from_awkward(ak.from_iter(data), 2)
    to_parquet(arr, tmpdir)
    files = fs.ls(tmpdir)
    assert [os.path.basename(_) for _ in sorted(files)] == [
        "part0.parquet",
        "part1.parquet",
    ]
    t = pq.read_table(tmpdir).to_pydict()
    if "data" in t:
        assert t["data"] == data
    else:
        assert t[""] == data


def test_write_roundtrip(tmpdir):
    tmpdir = str(tmpdir)
    arr = dak.from_awkward(ak.from_iter(data), 2)
    to_parquet(arr, tmpdir)
    arr = dak.from_parquet(tmpdir)


@pytest.mark.parametrize("columns", [None, ["minutes", "passes.to"], ["passes.*"]])
def test_unnamed_root(
    unnamed_root_parquet_file: str,
    columns: list[str] | None,
) -> None:
    daa = dak.from_parquet(
        unnamed_root_parquet_file,
        split_row_groups=True,
        columns=columns,
    )
    caa = ak.from_parquet(
        unnamed_root_parquet_file,
        columns=columns,
    )
    assert_eq(daa, caa, convert_to_lists=True)


@pytest.mark.parametrize("prefix", [None, "abc"])
def test_to_parquet_with_prefix(
    daa: dak.Array,
    tmp_path: pathlib.Path,
    prefix: str | None,
) -> None:
    dak.to_parquet(daa, str(tmp_path), prefix=prefix)
    files = list(tmp_path.glob("*"))
    for ifile in files:
        fname = ifile.parts[-1]
        if prefix is not None:
            assert fname.startswith(f"{prefix}")
        else:
            assert fname.startswith("part")


def test_from_parquet_with_report(
    daa: dak.Array,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    p = str(tmp_path_factory.mktemp("from_pq_with_report"))
    dak.to_parquet(daa, p)
    ds, report = dak.from_parquet(p, report=True)
    c_ds, c_report = dask.compute(dak.max(ds.points.x, axis=1), report)
    assert len(c_ds)
    assert c_report.columns.tolist()[0] == ["points.list.item.x"]


def test_split_before_selecting_bitmasked_parquet_field(tmp_path):
    mask = ak.index.IndexU8(np.array([0b11110000, 0b10101000], dtype=np.uint8))
    values = ak.contents.NumpyArray(np.arange(13, dtype=np.float64))
    masked = ak.contents.BitMaskedArray(
        mask, values, valid_when=True, length=13, lsb_order=False
    )
    records = ak.zip(
        {"a": masked, "b": masked, "unused": np.arange(13)},
        depth_limit=1,
    )
    path = tmp_path / "records.parquet"
    ak.to_parquet(records, path)
    result = dak.from_parquet(path).repartition(one_to_n=5).a
    assert result.compute(scheduler="synchronous").to_list() == records.a.to_list()
    (columns,) = dak.report_necessary_columns(result).values()
    assert columns == {"a", "b"}
