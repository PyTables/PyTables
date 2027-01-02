"""PyTables, hierarchical datasets in Python.

:URL: http://www.pytables.org/

PyTables is a package for managing hierarchical datasets and designed
to efficiently cope with extremely large amounts of data.

"""


# Load the blosc2 library:
# 1. In tables.libs/ sibling (delvewheel, Windows-only)
# 2. In tables
# 3. In site-packages/blosc2/lib/ (venv, conda env, or system Python;
#    same one where this tables is running)
# 4. Without a path (default, only the filename)
def _load_blosc2():
    import ctypes
    import platform
    import sysconfig
    from pathlib import Path

    search_paths = (
        # "delvewheel"
        Path(__file__).parent.with_suffix(".libs"),
        # tables package
        Path(__file__).parent,
        # "site-packages"
        Path(sysconfig.get_path("platlib")) / "blosc2" / "lib",
        # "site-packages" purelib - this should be redundant
        Path(sysconfig.get_path("purelib")) / "blosc2" / "lib",
        # "default"
        "",
    )
    platform_system = platform.system()
    ext = (
        "so"
        if platform_system == "Linux"
        else ("dylib" if platform_system == "Darwin" else "dll")
    )
    lib_name = "blosc2"
    lib_file = f"lib{lib_name}.{ext}"

    for where in search_paths:
        lib_path = Path(where) / lib_file
        if where == "" or lib_path.exists():
            try:
                ctypes.CDLL(str(lib_path))  # may be Path in Python 3.12+
                return True
            except OSError:
                pass

    import ctypes.util

    return ctypes.util.find_library(lib_name)


# Builds that link the extensions to Blosc2 with a library path (e.g. an
# rpath or an absolute install name) do not need the library to be found here.
# Only report it as missing if the extensions cannot be loaded either.
_blosc2_loaded = _load_blosc2()

from ._version import __version__

# Necessary imports to get versions stored on the cython extension
try:
    from .utilsextension import get_hdf5_version as _get_hdf5_version
except ModuleNotFoundError as exc:
    from pathlib import Path

    # The extensions are missing, which happens when the unbuilt package in
    # the root of a PyTables source checkout is imported by mistake.
    if (
        exc.name == "tables.utilsextension"
        and (Path(__file__).parent.parent / "setup.py").is_file()
    ):
        raise ImportError(
            "Error importing tables: you should not try to import tables "
            "from its source directory; please exit the PyTables source "
            "tree, and relaunch your Python interpreter from there."
        ) from exc
    raise
except ImportError as exc:
    if not _blosc2_loaded:
        raise RuntimeError("Blosc2 library not found.") from exc
    raise

hdf5_version = _get_hdf5_version()
"""The underlying HDF5 library version number.

.. versionadded:: 3.0

"""

from .atom import *  # noqa: F403
from .file import File, copy_file, open_file
from .leaf import Leaf, ChunkInfo
from .node import Node
from .array import Array
from .group import Group
from .table import Cols, Table, Column
from .utils import print_versions
from .carray import CArray
from .earray import EArray
from .flavor import restrict_flavors
from .filters import Filters
from .vlarray import VLArray
from .misc.enum import Enum

# Import the user classes from the proper modules
from .exceptions import (
    NodeError,
    ChunkError,
    FlavorError,
    HDF5ExtError,
    FileModeError,
    FlavorWarning,
    UndoRedoError,
    FiltersWarning,
    ClosedFileError,
    ClosedNodeError,
    DataTypeWarning,
    NoSuchNodeError,
    NotChunkedError,
    OldIndexWarning,
    UndoRedoWarning,
    NoSuchChunkError,
    NaturalNameWarning,
    PerformanceWarning,
    NotChunkAlignedError,
    PickleNotAllowedError,
    PickleSecurityWarning,
    ExperimentalFeatureWarning,
)
from .expression import Expr
from .description import *  # noqa: F403
from .unimplemented import Unknown, UnImplemented
from .utilsextension import (
    is_hdf5_file,
    is_pytables_file,
    which_lib_version,
    blosc_compressor_list,
    set_blosc_max_threads,
    silence_hdf5_messages,
    blosc2_compressor_list,
    set_blosc2_max_threads,
)
from .utilsextension import blosc_get_complib_info_ as blosc_get_complib_info
from .utilsextension import blosc2_get_complib_info_ as blosc2_get_complib_info
from .utilsextension import (
    blosc_compcode_to_compname_ as blosc_compcode_to_compname,
)
from .utilsextension import (
    blosc2_compcode_to_compname_ as blosc2_compcode_to_compname,
)

# List here only the objects we want to be publicly available
__all__ = [
    # Exceptions and warnings:
    "HDF5ExtError",
    "ClosedNodeError",
    "ClosedFileError",
    "FileModeError",
    "NaturalNameWarning",
    "NodeError",
    "NoSuchNodeError",
    "UndoRedoError",
    "UndoRedoWarning",
    "PerformanceWarning",
    "PickleNotAllowedError",
    "PickleSecurityWarning",
    "FlavorError",
    "FlavorWarning",
    "FiltersWarning",
    "DataTypeWarning",
    "ChunkError",
    "NotChunkedError",
    "NotChunkAlignedError",
    "NoSuchChunkError",
    "OldIndexWarning",
    "ExperimentalFeatureWarning",
    # Functions:
    "is_hdf5_file",
    "is_pytables_file",
    "which_lib_version",
    "copy_file",
    "open_file",
    "print_versions",
    "test",
    "split_type",
    "restrict_flavors",
    "set_blosc_max_threads",
    "set_blosc2_max_threads",
    "silence_hdf5_messages",
    # Helper classes:
    "IsDescription",
    "Description",
    "Filters",
    "Cols",
    "Column",
    "ChunkInfo",
    # Types:
    "Enum",
    # Atom types:
    "Atom",
    "StringAtom",
    "BoolAtom",
    "IntAtom",
    "UIntAtom",
    "Int8Atom",
    "UInt8Atom",
    "Int16Atom",
    "UInt16Atom",
    "Int32Atom",
    "UInt32Atom",
    "Int64Atom",
    "UInt64Atom",
    "FloatAtom",
    "Float32Atom",
    "Float64Atom",
    "ComplexAtom",
    "Complex32Atom",
    "Complex64Atom",
    "Complex128Atom",
    "TimeAtom",
    "Time32Atom",
    "Time64Atom",
    "EnumAtom",
    "PseudoAtom",
    "ObjectAtom",
    "VLStringAtom",
    "VLUnicodeAtom",
    # Column types:
    "Col",
    "StringCol",
    "BoolCol",
    "IntCol",
    "UIntCol",
    "Int8Col",
    "UInt8Col",
    "Int16Col",
    "UInt16Col",
    "Int32Col",
    "UInt32Col",
    "Int64Col",
    "UInt64Col",
    "FloatCol",
    "Float32Col",
    "Float64Col",
    "ComplexCol",
    "Complex32Col",
    "Complex64Col",
    "Complex128Col",
    "TimeCol",
    "Time32Col",
    "Time64Col",
    "EnumCol",
    # Node classes:
    "Node",
    "Group",
    "Leaf",
    "Table",
    "Array",
    "CArray",
    "EArray",
    "VLArray",
    "UnImplemented",
    "Unknown",
    # The File class:
    "File",
    # Expr class
    "Expr",
    # provisional
    "DateTime64Atom",
    "blosc_compcode_to_compname",
    "blosc2_compcode_to_compname",
    "blosc_get_complib_info",
    "blosc2_get_complib_info",
    "blosc_compressor_list",
    "blosc2_compressor_list",
]

if "Float16Atom" in locals():
    # float16 is new in numpy 1.6.0
    __all__.extend(("Float16Atom", "Float16Col"))

if "Float96Atom" in locals():
    __all__.extend(("Float96Atom", "Float96Col"))
    __all__.extend(("Complex192Atom", "Complex192Col"))

if "Float128Atom" in locals():
    __all__.extend(("Float128Atom", "Float128Col"))
    __all__.extend(("Complex256Atom", "Complex256Col"))


def get_pytables_version() -> str:
    import warnings

    warnings.warn(
        "the 'get_pytables_version()' function is deprecated and could be "
        "removed in future versions. Please use 'tables.__version__'",
        DeprecationWarning,
        stacklevel=2,
    )
    return __version__


def get_hdf5_version() -> str:
    import warnings

    warnings.warn(
        "the 'get_hdf5_version()' function is deprecated and could be "
        "removed in future versions. Please use 'tables.hdf5_version'",
        DeprecationWarning,
        stacklevel=2,
    )
    return hdf5_version


def test(verbose=False, heavy=False, failfast=False):
    """Run all the tests in the test suite.

    If *verbose* is set, the test suite will emit messages with full
    verbosity (not recommended unless you are looking into a certain
    problem).

    If *heavy* is set, the test suite will be run in *heavy* mode (you
    should be careful with this because it can take a lot of time and
    resources from your computer).

    Return 0 (os.EX_OK) if all tests pass, 1 in case of failure

    """
    import warnings

    from .tests import test as runtests

    warnings.warn(
        "the 'test()' function is deprecated and could be removed in future "
        "versions. "
        "Please refer to the Users Manual for information about how to run "
        "unit tests for PyTables.",
        DeprecationWarning,
        stacklevel=2,
    )
    return runtests(verbose=verbose, heavy=heavy, failfast=failfast)
