"""Utility scripts for PyTables.

This package contains some modules which provide a ``main()`` function
(with no arguments), so that they can be used as scripts.

"""

import os


def _split_file_node(value: str) -> tuple[str, str]:
    """Split filename[:nodepath] without treating a drive letter as a file."""
    drive, path = os.path.splitdrive(value)
    filename, sep, node = path.rpartition(":")
    if not sep:
        return value, "/"
    return drive + filename, node or "/"
