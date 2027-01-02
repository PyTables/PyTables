"""Create tests/data/vlstrings.h5, used by test_hdf5compat and test_basics.

Usage: python create_vlstrings.py OUTPUT.h5
It needs h5py and hdf5plugin (for the Blosc2 filter).
"""

import sys

import h5py
import numpy as np
import hdf5plugin  # noqa: F401  # registers the filters

WORDS = ["", "a", "déjà vu", "x" * 300, "日本語", "tail "]


def main(output):
    string = h5py.string_dtype()
    ascii_string = h5py.string_dtype("ascii")
    with h5py.File(output, "w") as h5file:
        # Datasets
        h5file.create_dataset("contiguous", data=WORDS)
        h5file.create_dataset(
            "gzip", data=WORDS, chunks=(4,), compression="gzip"
        )
        h5file.create_dataset(
            "enlargeable", data=WORDS, chunks=(4,), maxshape=(None,)
        )
        h5file.create_dataset(
            "blosc2",
            data=WORDS,
            chunks=(6,),
            compression=32026,
            compression_opts=(1, 0, 16, 96, 5, 1, 0),
        )
        h5file.create_dataset(
            "two_dims", data=np.array(WORDS, dtype=object).reshape(2, 3)
        )
        h5file.create_dataset("scalar", data="déjà vu")
        h5file.create_dataset(
            "empty", (0,), dtype=string, chunks=(4,), maxshape=(None,)
        )
        nulls = h5file.create_dataset("nulls", (6,), dtype=string, chunks=(2,))
        nulls[3] = "a"
        h5file.create_dataset(
            "ascii", data=["", "a", "bcd"], dtype=ascii_string
        )
        h5file.create_dataset(
            "invalid_utf8", data=[b"a", b"\xff", b"b"], dtype=string
        )
        h5file.create_dataset(
            "invalid_ascii",
            data=[b"a", "é".encode(), b"b"],
            dtype=ascii_string,
        )

        fill = h5file.create_dataset("fill", (3,), dtype=string, fillvalue="é")
        fill[1] = "a"

        # Not supported
        h5file.create_dataset("null_dataspace", data=h5py.Empty(string))
        h5file.create_dataset("array_type", (), dtype=np.dtype((string, (2,))))
        h5file.create_dataset(
            "table",
            data=np.array([("a", 1)], dtype=[("name", string), ("id", "i4")]),
        )


if __name__ == "__main__":
    main(sys.argv[1])
