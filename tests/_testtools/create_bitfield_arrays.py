"""Create the bitfield array fixture (requires h5py).

Usage: python create_bitfield_arrays.py OUTPUT.h5
"""

import sys
import argparse

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    native = "LE" if sys.byteorder == "little" else "BE"

    with h5py.File(args.output, "w") as file:
        for bits in (8, 16, 32, 64):
            values = np.array(
                [0, 1, 2, 128, 1 << (bits - 1), (1 << bits) - 1],
                dtype=f"u{bits // 8}",
            ).reshape(2, 3)
            memory_type = getattr(h5py.h5t, f"STD_B{bits}{native}")
            for endian in ("LE", "BE"):
                disk_type = getattr(h5py.h5t, f"STD_B{bits}{endian}")
                for layout in ("contiguous", "chunked", "extendable"):
                    maxdims = (
                        (h5py.h5s.UNLIMITED, 3)
                        if layout == "extendable"
                        else values.shape
                    )
                    space = h5py.h5s.create_simple(values.shape, maxdims)
                    properties = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
                    if layout != "contiguous":
                        properties.set_chunk((1, 3))
                    name = f"b{bits}_{endian.lower()}_{layout}".encode()
                    dataset = h5py.h5d.create(
                        file.id, name, disk_type, space, dcpl=properties
                    )
                    dataset.write(
                        h5py.h5s.ALL, h5py.h5s.ALL, values, mtype=memory_type
                    )


if __name__ == "__main__":
    main()
