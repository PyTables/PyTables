import sys
from unittest.mock import patch

import numpy as np
import pytest

import tables as tb
from tables.scripts import ptrepack


@pytest.mark.parametrize(
    "kind", ["array", "carray", "earray", "shaped_earray"]
)
@pytest.mark.parametrize("copy_range", [(1, 8, 3), (None, None, None)])
def test_copy_stats_match_destination(tmp_path, kind, copy_range):
    data = np.arange(120, dtype=np.int32).reshape(20, 6)
    with tb.open_file(tmp_path / "copy.h5", "w") as h5:
        if kind == "array":
            source = h5.create_array("/", "source", data)
        elif kind == "carray":
            source = h5.create_carray(
                "/", "source", obj=data, filters=tb.Filters(complevel=1)
            )
        elif kind == "earray":
            source = h5.create_earray("/", "source", obj=data)
        else:
            data = np.arange(240, dtype=np.int32).reshape(6, 20, 2)
            source = h5.create_earray(
                "/", "source", atom=tb.Int32Atom(shape=(2,)), shape=(6, 0)
            )
            source.append(data)
        source.nrowsinbuf = 2
        stats = {"leaves": 2, "bytes": 17}
        start, stop, step = copy_range
        copied = source.copy(
            "/", "copied", start=start, stop=stop, step=step, stats=stats
        )
        slices = [slice(None)] * data.ndim
        slices[source.maindim] = slice(start, stop, step)
        np.testing.assert_array_equal(copied.read(), data[tuple(slices)])
        assert stats == {"leaves": 3, "bytes": 17 + copied.size_in_memory}
        if kind == "carray":
            assert copied.filters == source.filters


def test_empty_earray_copy_stats(tmp_path):
    with tb.open_file(tmp_path / "empty.h5", "w") as h5:
        source = h5.create_earray(
            "/", "source", atom=tb.Int32Atom(), shape=(0, 6)
        )
        stats = {"leaves": 0, "bytes": 0}
        copied = source.copy("/", "copied", stats=stats)
        assert copied.shape == (0, 6)
        assert stats == {"leaves": 1, "bytes": 0}
        assert copied.size_in_memory == 0


def test_ptrepack_range_verbose_stats(tmp_path, capsys):
    source = tmp_path / "source.h5"
    destination = tmp_path / "destination.h5"
    data = np.arange(120, dtype=np.int32).reshape(20, 6)
    with tb.open_file(source, "w") as h5:
        h5.create_array("/", "data", data)
    argv = [
        "ptrepack",
        "--verbose",
        "--range=1,8,3",
        f"{source}:/data",
        f"{destination}:/data",
    ]
    with (
        patch.object(sys, "argv", argv),
        patch.object(ptrepack, "clock", side_effect=[0.0, 0.001]),
        patch.object(ptrepack, "cpuclock", side_effect=[0.0, 0.0005]),
    ):
        ptrepack.main()
    output = capsys.readouterr().out
    with tb.open_file(destination) as h5:
        copied = h5.root.data
        np.testing.assert_array_equal(copied.read(), data[1:8:3])
        assert copied.size_in_memory == 72
    assert "KBytes copied: 0.070" in output
    assert "Copied KB/s : 70" in output
