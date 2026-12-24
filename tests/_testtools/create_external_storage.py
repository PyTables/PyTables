"""Create the external storage fixture used by test_hdf5compat.

Usage: python create_external_storage.py [OUTPUT.h5]

The default output is ``external_storage.h5`` in the current directory; the
committed copy is ``tests/data/external_storage.h5``, created with h5py 3.12.1.
Only the HDF5 file is written.  The files it names (``external_storage.raw``
and ``external_storage_source.h5``) are created by the test itself, next to a
temporary copy of the fixture, so their contents are defined in the test.
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", nargs="?", default="external_storage.h5")
    args = parser.parse_args()

    record = np.dtype([("a", "<i4"), ("b", "<f8")])
    with h5py.File(args.output, "w") as f:
        # Raw data in external storage: 16 bytes at the start of the raw
        # file external_storage.raw, then 4 records.
        f.create_dataset(
            "efl_array",
            shape=(16,),
            dtype="u1",
            external=[("external_storage.raw", 0, 16)],
        )
        f.create_dataset(
            "efl_table",
            shape=(4,),
            dtype=record,
            external=[("external_storage.raw", 16, 4 * record.itemsize)],
        )
        # An ordinary dataset and virtual datasets mapped from `data` in
        # external_storage_source.h5 and in this same file.
        f["data"] = np.arange(4, dtype="<i8")
        for name, source in (
            ("vds_other", "external_storage_source.h5"),
            ("vds_same", "."),
        ):
            layout = h5py.VirtualLayout(shape=(4,), dtype="<i8")
            layout[:] = h5py.VirtualSource(source, "data", shape=(4,))
            f.create_virtual_dataset(name, layout, fillvalue=-1)
        # Same-file virtual datasets whose source reads other files.
        layout = h5py.VirtualLayout(shape=(16,), dtype="u1")
        layout[:] = h5py.VirtualSource(".", "efl_array", shape=(16,))
        f.create_virtual_dataset("vds_same_efl", layout, fillvalue=0)
        layout = h5py.VirtualLayout(shape=(4,), dtype="<i8")
        layout[:] = h5py.VirtualSource(".", "vds_other", shape=(4,))
        f.create_virtual_dataset("vds_same_vds", layout, fillvalue=-1)
        f["elink"] = h5py.ExternalLink("external_storage_source.h5", "/")
        layout = h5py.VirtualLayout(shape=(4,), dtype="<i8")
        layout[:] = h5py.VirtualSource(".", "elink/data", shape=(4,))
        f.create_virtual_dataset("vds_same_elink", layout, fillvalue=-1)


if __name__ == "__main__":
    main()
