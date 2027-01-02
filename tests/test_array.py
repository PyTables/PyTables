import sys
import tempfile
from pathlib import Path

import numpy as np

import tables as tb
from tests import common
from tables.utils import print_versions


class BasicTestCase(common.PyTablesTestCase):
    """Basic test for all the supported typecodes present in numpy.

    All of them are included on pytables.

    """

    endiancheck = False

    def write_read(self, testarray):
        a = testarray
        if common.verbose:
            print("\n", "-=" * 30)
            print(
                f"Running test for array with type '{a.dtype.type}'", end=" "
            )
            print("for class check:", self.title)

        # Create an instance of HDF5 file
        filename = tempfile.mktemp(".h5")
        try:
            with tb.open_file(filename, mode="w") as fileh:
                root = fileh.root

                # Create the array under root and name 'somearray'
                if self.endiancheck and a.dtype.kind != "S":
                    b = a.byteswap().view(dtype=a.dtype.newbyteorder())
                    a = b

                fileh.create_array(root, "somearray", a, "Some array")

            # Re-open the file in read-only mode
            with tb.open_file(filename, mode="r") as fileh:
                root = fileh.root

                # Read the saved array
                b = root.somearray.read()

                # Compare them. They should be equal.
                if common.verbose and not common.allequal(a, b):
                    print("Write and read arrays differ!")
                    # print("Array written:", a)
                    print("Array written shape:", a.shape)
                    print("Array written itemsize:", a.itemsize)
                    print("Array written type:", a.dtype.type)
                    # print("Array read:", b)
                    print("Array read shape:", b.shape)
                    print("Array read itemsize:", b.itemsize)
                    print("Array read type:", b.dtype.type)
                    if a.dtype.kind != "S":
                        print("Array written byteorder:", a.dtype.byteorder)
                        print("Array read byteorder:", b.dtype.byteorder)

                # Check strictly the array equality
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(a.shape, root.somearray.shape)
                if a.dtype.kind == "S":
                    self.assertEqual(root.somearray.atom.type, "string")
                else:
                    self.assertEqual(a.dtype.type, b.dtype.type)
                    self.assertEqual(
                        a.dtype.type, root.somearray.atom.dtype.type
                    )
                    abo = tb.utils.byteorders[a.dtype.byteorder]
                    bbo = tb.utils.byteorders[b.dtype.byteorder]
                    if abo != "irrelevant":
                        self.assertEqual(abo, root.somearray.byteorder)
                        self.assertEqual(bbo, sys.byteorder)
                        if self.endiancheck:
                            self.assertNotEqual(bbo, abo)

                obj = root.somearray
                self.assertEqual(obj.flavor, "numpy")
                self.assertEqual(obj.shape, a.shape)
                self.assertEqual(obj.ndim, a.ndim)
                self.assertEqual(obj.chunkshape, None)
                if a.shape:
                    nrows = a.shape[0]
                else:
                    # scalar
                    nrows = 1

                self.assertEqual(obj.nrows, nrows)

                self.assertTrue(common.allequal(a, b))
        finally:
            # Then, delete the file
            Path(filename).unlink()

    def write_read_out_arg(self, testarray):
        a = testarray

        if common.verbose:
            print("\n", "-=" * 30)
            print(
                f"Running test for array with type '{a.dtype.type}'", end=" "
            )
            print("for class check:", self.title)

        # Create an instance of HDF5 file
        filename = tempfile.mktemp(".h5")
        try:
            with tb.open_file(filename, mode="w") as fileh:
                root = fileh.root

                # Create the array under root and name 'somearray'
                if self.endiancheck and a.dtype.kind != "S":
                    b = a.byteswap().view(dtype=a.dtype.newbyteorder())
                    a = b

                fileh.create_array(root, "somearray", a, "Some array")

            # Re-open the file in read-only mode
            with tb.open_file(filename, mode="r") as fileh:
                root = fileh.root

                # Read the saved array
                b = np.empty_like(a, dtype=a.dtype)
                root.somearray.read(out=b)

                # Check strictly the array equality
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(a.shape, root.somearray.shape)
                if a.dtype.kind == "S":
                    self.assertEqual(root.somearray.atom.type, "string")
                else:
                    self.assertEqual(a.dtype.type, b.dtype.type)
                    self.assertEqual(
                        a.dtype.type, root.somearray.atom.dtype.type
                    )
                    abo = tb.utils.byteorders[a.dtype.byteorder]
                    bbo = tb.utils.byteorders[b.dtype.byteorder]
                    if abo != "irrelevant":
                        self.assertEqual(abo, root.somearray.byteorder)
                        self.assertEqual(abo, bbo)
                        if self.endiancheck:
                            self.assertNotEqual(bbo, sys.byteorder)

                self.assertTrue(common.allequal(a, b))
        finally:
            # Then, delete the file
            Path(filename).unlink()

    def write_read_atom_shape_args(self, testarray):
        a = testarray
        atom = tb.Atom.from_dtype(a.dtype)
        shape = a.shape
        byteorder = None

        if common.verbose:
            print("\n", "-=" * 30)
            print(
                f"Running test for array with type '{a.dtype.type}'", end=" "
            )
            print("for class check:", self.title)

        # Create an instance of HDF5 file
        filename = tempfile.mktemp(".h5")
        try:
            with tb.open_file(filename, mode="w") as fileh:
                root = fileh.root

                # Create the array under root and name 'somearray'
                if self.endiancheck and a.dtype.kind != "S":
                    b = a.byteswap().view(dtype=a.dtype.newbyteorder())
                    if b.dtype.byteorder in (">", "<"):
                        byteorder = tb.utils.byteorders[b.dtype.byteorder]
                    a = b

                ptarr = fileh.create_array(
                    root,
                    "somearray",
                    atom=atom,
                    shape=shape,
                    title="Some array",
                    # specify the byteorder explicitly
                    # since there is no way to deduce
                    # it in this case
                    byteorder=byteorder,
                )
                self.assertEqual(shape, ptarr.shape)
                self.assertEqual(atom, ptarr.atom)
                ptarr[...] = a

            # Re-open the file in read-only mode
            with tb.open_file(filename, mode="r") as fileh:
                root = fileh.root

                # Read the saved array
                b = root.somearray.read()

                # Compare them. They should be equal.
                if common.verbose and not common.allequal(a, b):
                    print("Write and read arrays differ!")
                    # print("Array written:", a)
                    print("Array written shape:", a.shape)
                    print("Array written itemsize:", a.itemsize)
                    print("Array written type:", a.dtype.type)
                    # print("Array read:", b)
                    print("Array read shape:", b.shape)
                    print("Array read itemsize:", b.itemsize)
                    print("Array read type:", b.dtype.type)
                    if a.dtype.kind != "S":
                        print("Array written byteorder:", a.dtype.byteorder)
                        print("Array read byteorder:", b.dtype.byteorder)

                # Check strictly the array equality
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(a.shape, root.somearray.shape)
                if a.dtype.kind == "S":
                    self.assertEqual(root.somearray.atom.type, "string")
                else:
                    self.assertEqual(a.dtype.type, b.dtype.type)
                    self.assertEqual(
                        a.dtype.type, root.somearray.atom.dtype.type
                    )
                    abo = tb.utils.byteorders[a.dtype.byteorder]
                    bbo = tb.utils.byteorders[b.dtype.byteorder]
                    if abo != "irrelevant":
                        self.assertEqual(abo, root.somearray.byteorder)
                        self.assertEqual(bbo, sys.byteorder)
                        if self.endiancheck:
                            self.assertNotEqual(bbo, abo)

                obj = root.somearray
                self.assertEqual(obj.flavor, "numpy")
                self.assertEqual(obj.shape, a.shape)
                self.assertEqual(obj.ndim, a.ndim)
                self.assertEqual(obj.chunkshape, None)
                if a.shape:
                    nrows = a.shape[0]
                else:
                    # scalar
                    nrows = 1

                self.assertEqual(obj.nrows, nrows)

                self.assertTrue(common.allequal(a, b))
        finally:
            # Then, delete the file
            Path(filename).unlink()

    def setup00_char(self):
        """Data integrity during recovery (character objects)"""

        if not isinstance(self.tupleChar, np.ndarray):
            a = np.array(self.tupleChar, dtype="S")
        else:
            a = self.tupleChar

        return a

    def test00_char(self):
        a = self.setup00_char()
        self.write_read(a)

    def test00_char_out_arg(self):
        a = self.setup00_char()
        self.write_read_out_arg(a)

    def test00_char_atom_shape_args(self):
        a = self.setup00_char()
        self.write_read_atom_shape_args(a)

    def test00b_char(self):
        """Data integrity during recovery (string objects)"""

        a = self.tupleChar

        filename = tempfile.mktemp(".h5")
        try:
            # Create an instance of HDF5 file
            with tb.open_file(filename, mode="w") as fileh:
                fileh.create_array(fileh.root, "somearray", a, "Some array")

            # Re-open the file in read-only mode
            with tb.open_file(filename, mode="r") as fileh:
                # Read the saved array
                b = fileh.root.somearray.read()
                if isinstance(a, bytes):
                    self.assertEqual(type(b), bytes)
                    self.assertEqual(a, b)
                else:
                    # If a is not a python string, then it should be a list
                    # or ndarray
                    self.assertIn(type(b), [list, np.ndarray])
        finally:
            # Then, delete the file
            Path(filename).unlink()

    def test00b_char_out_arg(self):
        """Data integrity during recovery (string objects)"""

        a = self.tupleChar

        filename = tempfile.mktemp(".h5")
        try:
            # Create an instance of HDF5 file
            with tb.open_file(filename, mode="w") as fileh:
                fileh.create_array(fileh.root, "somearray", a, "Some array")

            # Re-open the file in read-only mode
            with tb.open_file(filename, mode="r") as fileh:
                # Read the saved array
                b = np.empty_like(a)
                if fileh.root.somearray.flavor != "numpy":
                    self.assertRaises(
                        TypeError, lambda: fileh.root.somearray.read(out=b)
                    )
                else:
                    fileh.root.somearray.read(out=b)
                self.assertIsInstance(b, np.ndarray)
        finally:
            # Then, delete the file
            Path(filename).unlink()

    def test00b_char_atom_shape_args(self):
        """Data integrity during recovery (string objects)"""

        a = self.tupleChar

        filename = tempfile.mktemp(".h5")
        try:
            # Create an instance of HDF5 file
            with tb.open_file(filename, mode="w") as fileh:
                nparr = np.asarray(a)
                atom = tb.Atom.from_dtype(nparr.dtype)
                shape = nparr.shape
                if nparr.dtype.byteorder in (">", "<"):
                    byteorder = tb.utils.byteorders[nparr.dtype.byteorder]
                else:
                    byteorder = None

                ptarr = fileh.create_array(
                    fileh.root,
                    "somearray",
                    atom=atom,
                    shape=shape,
                    byteorder=byteorder,
                    title="Some array",
                )
                self.assertEqual(shape, ptarr.shape)
                self.assertEqual(atom, ptarr.atom)
                ptarr[...] = a

            # Re-open the file in read-only mode
            with tb.open_file(filename, mode="r") as fileh:
                # Read the saved array
                b = np.empty_like(a)
                if fileh.root.somearray.flavor != "numpy":
                    self.assertRaises(
                        TypeError, lambda: fileh.root.somearray.read(out=b)
                    )
                else:
                    fileh.root.somearray.read(out=b)
                self.assertIsInstance(b, np.ndarray)
        finally:
            # Then, delete the file
            Path(filename).unlink()

    def setup01_char_nc(self):
        """Data integrity during recovery (non-contiguous character objects)"""

        if not isinstance(self.tupleChar, np.ndarray):
            a = np.array(self.tupleChar, dtype="S")
        else:
            a = self.tupleChar
        if a.ndim == 0:
            b = a.copy()
        else:
            b = a[::2]
            # Ensure that this numpy string is non-contiguous
            if len(b) > 1:
                self.assertEqual(b.flags.contiguous, False)
        return b

    def test01_char_nc(self):
        b = self.setup01_char_nc()
        self.write_read(b)

    def test01_char_nc_out_arg(self):
        b = self.setup01_char_nc()
        self.write_read_out_arg(b)

    def test01_char_nc_atom_shape_args(self):
        b = self.setup01_char_nc()
        self.write_read_atom_shape_args(b)

    def test02_types(self):
        """Data integrity during recovery (numerical types)"""

        typecodes = [
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float32",
            "float64",
            "complex64",
            "complex128",
        ]

        for name in (
            "float16",
            "float96",
            "float128",
            "complex192",
            "complex256",
        ):
            atomname = name.capitalize() + "Atom"
            if hasattr(tb, atomname):
                typecodes.append(name)

        for typecode in typecodes:
            a = np.array(self.tupleInt, typecode)
            self.write_read(a)
            b = np.array(self.tupleInt, typecode)
            self.write_read_out_arg(b)
            c = np.array(self.tupleInt, typecode)
            self.write_read_atom_shape_args(c)

    def test03_types_nc(self):
        """Data integrity during recovery (non-contiguous numerical types)"""

        typecodes = [
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float32",
            "float64",
            "complex64",
            "complex128",
        ]

        for name in (
            "float16",
            "float96",
            "float128",
            "complex192",
            "complex256",
        ):
            atomname = name.capitalize() + "Atom"
            if hasattr(tb, atomname):
                typecodes.append(name)

        for typecode in typecodes:
            a = np.array(self.tupleInt, typecode)
            if a.ndim == 0:
                b1 = a.copy()
                b2 = a.copy()
                b3 = a.copy()
            else:
                b1 = a[::2]
                b2 = a[::2]
                b3 = a[::2]
                # Ensure that this array is non-contiguous
                if len(b1) > 1:
                    self.assertEqual(b1.flags.contiguous, False)
                if len(b2) > 1:
                    self.assertEqual(b2.flags.contiguous, False)
                if len(b3) > 1:
                    self.assertEqual(b3.flags.contiguous, False)
            self.write_read(b1)
            self.write_read_out_arg(b2)
            self.write_read_atom_shape_args(b3)


class Basic0DOneTestCase(BasicTestCase):
    # Scalar case
    title = "Rank-0 case 1"
    tupleInt = 3
    tupleChar = b"3"
    endiancheck = True


class Basic0DTwoTestCase(BasicTestCase):
    # Scalar case
    title = "Rank-0 case 2"
    tupleInt = 33
    tupleChar = b"33"
    endiancheck = True


class Basic1DZeroTestCase(BasicTestCase):
    # This test case is not supported by PyTables (HDF5 limitations)
    # 1D case
    title = "Rank-1 case 0"
    tupleInt = ()
    tupleChar = ()
    endiancheck = False


class Basic1DOneTestCase(BasicTestCase):
    # 1D case
    title = "Rank-1 case 1"
    tupleInt = (3,)
    tupleChar = (b"a",)
    endiancheck = True


class Basic1DTwoTestCase(BasicTestCase):
    # 1D case
    title = "Rank-1 case 2"
    tupleInt = (3, 4)
    tupleChar = (b"aaa",)
    endiancheck = True


class Basic1DThreeTestCase(BasicTestCase):
    # 1D case
    title = "Rank-1 case 3"
    tupleInt = (3, 4, 5)
    tupleChar = (
        b"aaa",
        b"bbb",
    )
    endiancheck = True


class Basic2DOneTestCase(BasicTestCase):
    # 2D case
    title = "Rank-2 case 1"
    tupleInt = np.array(np.arange((4) ** 2)).reshape((4,) * 2)
    tupleChar = np.array(["abc"] * 3**2, dtype="S3").reshape((3,) * 2)
    endiancheck = True


class Basic2DTwoTestCase(BasicTestCase):
    # 2D case, with a multidimensional dtype
    title = "Rank-2 case 2"
    tupleInt = np.tile(np.arange(4, dtype=np.int64), [4, 1])
    tupleChar = np.array(["abc"] * 3, dtype=("S3", (3,)))
    endiancheck = True


class Basic10DTestCase(BasicTestCase):
    # 10D case
    title = "Rank-10 test"
    tupleInt = np.array(np.arange((2) ** 10)).reshape((2,) * 10)
    tupleChar = np.array(["abc"] * 2**10, dtype="S3").reshape((2,) * 10)
    endiancheck = True


class Basic32DTestCase(BasicTestCase):
    # 32D case (maximum)
    title = "Rank-32 test"
    tupleInt = np.array((32,)).reshape((1,) * 32)
    tupleChar = np.array(["121"], dtype="S3").reshape((1,) * 32)


class ReadOutArgumentTests(common.TempFileMixin, common.PyTablesTestCase):
    def setUp(self):
        super().setUp()
        self.size = 1000

    def create_array(self):
        array = np.arange(self.size, dtype="f8")
        disk_array = self.h5file.create_array("/", "array", array)
        return array, disk_array

    def test_read_entire_array(self):
        array, disk_array = self.create_array()
        out_buffer = np.empty((self.size,), "f8")
        disk_array.read(out=out_buffer)
        np.testing.assert_equal(out_buffer, array)

    def test_read_contiguous_slice1(self):
        array, disk_array = self.create_array()
        out_buffer = np.arange(self.size, dtype="f8")
        out_buffer = np.random.permutation(out_buffer)
        out_buffer_orig = out_buffer.copy()
        start = self.size // 2
        disk_array.read(start=start, stop=self.size, out=out_buffer[start:])
        np.testing.assert_equal(out_buffer[start:], array[start:])
        np.testing.assert_equal(out_buffer[:start], out_buffer_orig[:start])

    def test_read_contiguous_slice2(self):
        array, disk_array = self.create_array()
        out_buffer = np.arange(self.size, dtype="f8")
        out_buffer = np.random.permutation(out_buffer)
        out_buffer_orig = out_buffer.copy()
        start = self.size // 4
        stop = self.size - start
        disk_array.read(start=start, stop=stop, out=out_buffer[start:stop])
        np.testing.assert_equal(out_buffer[start:stop], array[start:stop])
        np.testing.assert_equal(out_buffer[:start], out_buffer_orig[:start])
        np.testing.assert_equal(out_buffer[stop:], out_buffer_orig[stop:])

    def test_read_non_contiguous_slice_contiguous_buffer(self):
        array, disk_array = self.create_array()
        out_buffer = np.empty((self.size // 2,), dtype="f8")
        disk_array.read(start=0, stop=self.size, step=2, out=out_buffer)
        np.testing.assert_equal(out_buffer, array[0 : self.size : 2])

    def test_read_non_contiguous_buffer(self):
        _, disk_array = self.create_array()
        out_buffer = np.empty((self.size,), "f8")
        out_buffer_slice = out_buffer[0 : self.size : 2]

        with self.assertRaisesRegex(
            ValueError, "output array not C contiguous"
        ):
            disk_array.read(0, self.size, 2, out_buffer_slice)

    def test_read_only_buffer(self):
        _, disk_array = self.create_array()
        out_buffer = np.frombuffer(bytes(self.size * 8), dtype="f8")

        with self.assertRaisesRegex(ValueError, "output array is read-only"):
            disk_array.read(0, self.size, 1, out_buffer)

    def test_buffer_too_small(self):
        _, disk_array = self.create_array()
        out_buffer = np.empty((self.size // 2,), "f8")
        self.assertRaises(
            ValueError, disk_array.read, 0, self.size, 1, out_buffer
        )
        try:
            disk_array.read(0, self.size, 1, out_buffer)
        except ValueError as exc:
            self.assertIn("output array size invalid, got", str(exc))

    def test_buffer_too_large(self):
        _, disk_array = self.create_array()
        out_buffer = np.empty((self.size + 1,), "f8")
        self.assertRaises(
            ValueError, disk_array.read, 0, self.size, 1, out_buffer
        )
        try:
            disk_array.read(0, self.size, 1, out_buffer)
        except ValueError as exc:
            self.assertIn("output array size invalid, got", str(exc))


class NumericReadTestCase(
    common.DataspacesMixin, common.TempFileMixin, common.PyTablesTestCase
):
    """Test that reading numbers leaves nothing behind."""

    def test_scalar_out(self):
        # A scalar is also read for an empty range, so `out` must hold it.
        scalar = self.h5file.create_array("/", "scalar", np.int64(7))
        memory = np.zeros(3, dtype="int64")
        with self.assertRaises(ValueError):
            scalar.read(0, 0, out=memory[1:1])
        self.assertEqual(memory.tolist(), [0, 0, 0])
        out = np.zeros((), dtype="int64")
        scalar.read(0, 0, out=out)
        self.assertEqual(out[()], 7)

    def test_scalar_dataspaces(self):
        scalar = self.h5file.create_array("/", "scalar", np.int64(7))
        self.check_dataspaces(scalar.__getitem__, ())
        self.check_dataspaces(scalar.read)

    def open_broken_array(self):
        """Get an array whose data does not match its checksum."""
        data = np.array([5, 6, 7], dtype="int64")
        filters = tb.Filters(fletcher32=True)
        self.h5file.create_carray("/", "array", obj=data, filters=filters)
        self.h5file.close()
        path = Path(self.h5fname)
        content = path.read_bytes()
        self.assertEqual(content.count(data.tobytes()), 1)
        path.write_bytes(content.replace(data.tobytes(), bytes(data.nbytes)))
        self.h5file = tb.open_file(self.h5fname)
        return self.h5file.root.array

    def test_failing_read(self):
        array = self.open_broken_array()
        for func, *args in (
            (array.read,),
            (array.__getitem__, slice(None)),
            (array.__getitem__, [1, 0]),
            (array.__getitem__, np.array([False, True, True])),
        ):
            with self.subTest(func=func.__name__, args=args):
                self.check_dataspaces(func, *args, error=tb.HDF5ExtError)

    def test_failing_read_cause(self):
        # The error has the back trace of HDF5, in spite of the cleanup.
        array = self.open_broken_array()
        for func, *args in (
            (array.read,),
            (array.__getitem__, [1, 0]),
            (array.__getitem__, np.array([False, True, True])),
        ):
            with self.subTest(func=func.__name__, args=args):
                with self.assertRaises(tb.HDF5ExtError) as caught:
                    func(*args)
                functions = [
                    entry[2] for entry in caught.exception.h5backtrace
                ]
                self.assertIn("H5Dread", functions)


class SizeOnDiskInMemoryPropertyTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    def setUp(self):
        super().setUp()
        self.array_size = (10, 10)
        self.array = self.h5file.create_array(
            "/", "somearray", np.zeros(self.array_size, "i4")
        )

    def test_all_zeros(self):
        self.assertEqual(self.array.size_on_disk, 10 * 10 * 4)
        self.assertEqual(self.array.size_in_memory, 10 * 10 * 4)


class UnalignedAndComplexTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    """Basic test for all the supported typecodes present in numpy.

    Most of them are included on PyTables.

    """

    def setUp(self):
        super().setUp()
        self.root = self.h5file.root

    def write_read(self, test_array):
        if common.verbose:
            print("\n", "-=" * 30)
            print(
                f"\nRunning test for array with type '{test_array.dtype.type}'"
            )

        # Create the array under root and name 'somearray'
        a = test_array
        if self.endiancheck:
            byteorder = {"little": "big", "big": "little"}[sys.byteorder]
        else:
            byteorder = sys.byteorder

        self.h5file.create_array(
            self.root, "somearray", a, "Some array", byteorder=byteorder
        )

        if self.reopen:
            self._reopen()
            self.root = self.h5file.root

        # Read the saved array
        b = self.root.somearray.read()

        # Get an array to be compared in the correct byteorder
        c = a.view(a.dtype.newbyteorder(byteorder))

        # Compare them. They should be equal.
        if not common.allequal(c, b) and common.verbose:
            print("Write and read arrays differ!")
            print("Array written:", a)
            print("Array written shape:", a.shape)
            print("Array written itemsize:", a.itemsize)
            print("Array written type:", a.dtype.type)
            print("Array read:", b)
            print("Array read shape:", b.shape)
            print("Array read itemsize:", b.itemsize)
            print("Array read type:", b.dtype.type)

        # Check strictly the array equality
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.shape, self.root.somearray.shape)
        if a.dtype.byteorder != "|":
            self.assertEqual(a.dtype, b.dtype)
            self.assertEqual(a.dtype, self.root.somearray.atom.dtype)
            self.assertEqual(
                tb.utils.byteorders[b.dtype.byteorder], sys.byteorder
            )
            self.assertEqual(self.root.somearray.byteorder, byteorder)

        self.assertTrue(common.allequal(c, b))

    def test01_signedShort_unaligned(self):
        """Checking an unaligned signed short integer array"""

        r = np.rec.array(b"a" * 200, formats="i1,f4,i2", shape=10)
        a = r["f2"]
        # Ensure that this array is non-aligned
        self.assertEqual(a.flags.aligned, False)
        self.assertEqual(a.dtype.type, np.int16)
        self.write_read(a)

    def test02_float_unaligned(self):
        """Checking an unaligned single precision array"""

        r = np.rec.array(b"a" * 200, formats="i1,f4,i2", shape=10)
        a = r["f1"]
        # Ensure that this array is non-aligned
        self.assertEqual(a.flags.aligned, 0)
        self.assertEqual(a.dtype.type, np.float32)
        self.write_read(a)

    def test03_byte_offset(self):
        """Checking an offset byte array"""

        r = np.arange(100, dtype=np.int8).reshape((10, 10))
        a = r[2]
        self.write_read(a)

    def test04_short_offset(self):
        """Checking an offset unsigned short int precision array"""

        r = np.arange(100, dtype=np.uint32).reshape((10, 10))
        a = r[2]
        self.write_read(a)

    def test05_int_offset(self):
        """Checking an offset integer array"""

        r = np.arange(100, dtype=np.int32).reshape((10, 10))
        a = r[2]
        self.write_read(a)

    def test06_longlongint_offset(self):
        """Checking an offset long long integer array"""

        r = np.arange(100, dtype=np.int64).reshape((10, 10))
        a = r[2]
        self.write_read(a)

    def test07_float_offset(self):
        """Checking an offset single precision array"""

        r = np.arange(100, dtype=np.float32).reshape((10, 10))
        a = r[2]
        self.write_read(a)

    def test08_double_offset(self):
        """Checking an offset double precision array"""

        r = np.arange(100, dtype=np.float64).reshape((10, 10))
        a = r[2]
        self.write_read(a)

    def test09_float_offset_unaligned(self):
        """Checking an unaligned and offset single precision array"""

        r = np.rec.array(b"a" * 200, formats="i1,3f4,i2", shape=10)
        a = r["f1"][3]
        # Ensure that this array is non-aligned
        self.assertEqual(a.flags.aligned, False)
        self.assertEqual(a.dtype.type, np.float32)
        self.write_read(a)

    def test10_double_offset_unaligned(self):
        """Checking an unaligned and offset double precision array"""

        r = np.rec.array(b"a" * 400, formats="i1,3f8,i2", shape=10)
        a = r["f1"][3]
        # Ensure that this array is non-aligned
        self.assertEqual(a.flags.aligned, False)
        self.assertEqual(a.dtype.type, np.float64)
        self.write_read(a)

    def test11_int_byteorder(self):
        """Checking setting data with different byteorder in a range
        (integer)"""

        # Save an array with the reversed byteorder on it
        a = np.arange(25, dtype=np.int32).reshape(5, 5)
        a = a.byteswap()
        a = a.view(a.dtype.newbyteorder())
        array = self.h5file.create_array(
            self.h5file.root, "array", a, "byteorder (int)"
        )
        # Read a subarray (got an array with the machine byteorder)
        b = array[2:4, 3:5]
        b = b.byteswap()
        b = b.view(b.dtype.newbyteorder())
        # Set this subarray back to the array
        array[2:4, 3:5] = b
        b = b.byteswap()
        b = b.view(b.dtype.newbyteorder())
        # Set this subarray back to the array
        array[2:4, 3:5] = b
        # Check that the array is back in the correct byteorder
        c = array[...]
        if common.verbose:
            print("byteorder of array on disk-->", array.byteorder)
            print("byteorder of subarray-->", b.dtype.byteorder)
            print("subarray-->", b)
            print("retrieved array-->", c)
        self.assertTrue(common.allequal(a, c))

    def test12_float_byteorder(self):
        """Checking setting data with different byteorder in a range (float)"""

        # Save an array with the reversed byteorder on it
        a = np.arange(25, dtype=np.float64).reshape(5, 5)
        a = a.byteswap()
        a = a.view(a.dtype.newbyteorder())
        array = self.h5file.create_array(
            self.h5file.root, "array", a, "byteorder (float)"
        )
        # Read a subarray (got an array with the machine byteorder)
        b = array[2:4, 3:5]
        b = b.byteswap()
        b = b.view(b.dtype.newbyteorder())
        # Set this subarray back to the array
        array[2:4, 3:5] = b
        b = b.byteswap()
        b = b.view(b.dtype.newbyteorder())
        # Set this subarray back to the array
        array[2:4, 3:5] = b
        # Check that the array is back in the correct byteorder
        c = array[...]
        if common.verbose:
            print("byteorder of array on disk-->", array.byteorder)
            print("byteorder of subarray-->", b.dtype.byteorder)
            print("subarray-->", b)
            print("retrieved array-->", c)
        self.assertTrue(common.allequal(a, c))


class ComplexNotReopenNotEndianTestCase(UnalignedAndComplexTestCase):
    endiancheck = False
    reopen = False


class ComplexReopenNotEndianTestCase(UnalignedAndComplexTestCase):
    endiancheck = False
    reopen = True


class ComplexNotReopenEndianTestCase(UnalignedAndComplexTestCase):
    endiancheck = True
    reopen = False


class ComplexReopenEndianTestCase(UnalignedAndComplexTestCase):
    endiancheck = True
    reopen = True


class GroupsArrayTestCase(common.TempFileMixin, common.PyTablesTestCase):
    """This test class checks combinations of arrays with groups."""

    def test00_iterativeGroups(self):
        """Checking combinations of arrays with groups."""

        if common.verbose:
            print("\n", "-=" * 30)
            print(
                f"Running {self.__class__.__name__}.test00_iterativeGroups..."
            )

        # Get the root group
        group = self.h5file.root

        # Set the type codes to test
        # The typecodes below does expose an ambiguity that is reported in:
        # http://projects.scipy.org/scipy/numpy/ticket/283 and
        # http://projects.scipy.org/scipy/numpy/ticket/290
        typecodes = [
            "b",
            "B",
            "h",
            "H",
            "i",
            "I",
            "l",
            "L",
            "q",
            "f",
            "d",
            "F",
            "D",
        ]

        if hasattr(tb, "Float16Atom"):
            typecodes.append("e")
        if hasattr(tb, "Float96Atom") or hasattr(tb, "Float128Atom"):
            typecodes.append("g")
        if hasattr(tb, "Complex192Atom") or hasattr(tb, "Complex256Atom"):
            typecodes.append("G")

        for i, typecode in enumerate(typecodes):
            a = np.ones((3,), typecode)
            dsetname = "array_" + typecode
            if common.verbose:
                print("Creating dataset:", group._g_join(dsetname))
            self.h5file.create_array(group, dsetname, a, "Large array")
            group = self.h5file.create_group(group, "group" + str(i))

        # Reopen the file
        self._reopen()

        # Get the root group
        group = self.h5file.root

        # Get the metadata on the previously saved arrays
        for i, typecode in enumerate(typecodes):
            # Create an array for later comparison
            a = np.ones((3,), typecode)
            # Get the dset object hanging from group
            dset = getattr(group, "array_" + typecode)
            # Get the actual array
            b = dset.read()
            if common.verbose:
                print("Info from dataset:", dset._v_pathname)
                print("  shape ==>", dset.shape, end=" ")
                print(f"  type ==> {dset.atom.dtype}")
                print("Array b read from file. Shape: ==>", b.shape, end=" ")
                print(f". Type ==> {b.dtype}")
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(common.allequal(a, b))

            # Iterate over the next group
            group = getattr(group, "group" + str(i))

    def test01_largeRankArrays(self):
        """Checking creation of large rank arrays (0 < rank <= 32)
        It also uses arrays ranks which ranges until maxrank.
        """

        # maximum level of recursivity (deepest group level) achieved:
        # maxrank = 32 (for an effective maximum rank of 32)
        # This limit is due to HDF5 library limitations.
        minrank = 1
        maxrank = 32

        if common.verbose:
            print("\n", "-=" * 30)
            print(
                f"Running {self.__class__.__name__}.test01_largeRankArrays..."
            )
            print("Maximum rank for tested arrays:", maxrank)

        group = self.h5file.root
        if common.verbose:
            print("Rank array writing progress: ", end=" ")
        for rank in range(minrank, maxrank + 1):
            # Create an array of integers, with incrementally bigger ranges
            a = np.ones((1,) * rank, np.int32)
            if common.verbose:
                print(f"{rank:3d},", end=" ")
            self.h5file.create_array(group, "array", a, f"Rank: {rank}")
            group = self.h5file.create_group(group, "group" + str(rank))

        # Reopen the file
        self._reopen()

        group = self.h5file.root
        if common.verbose:
            print()
            print("Rank array reading progress: ")
        # Get the metadata on the previously saved arrays
        for rank in range(minrank, maxrank + 1):
            # Create an array for later comparison
            a = np.ones((1,) * rank, np.int32)
            # Get the actual array
            b = group.array.read()
            if common.verbose:
                print(f"{rank:3d},", end=" ")
            if common.verbose and not common.allequal(a, b):
                print("Info from dataset:", group.array._v_pathname)
                print("  Shape: ==>", group.array.shape, end=" ")
                print(f"  typecode ==> {group.array.typecode:c}")
                print("Array b read from file. Shape: ==>", b.shape, end=" ")
                print(f". Type ==> {b.dtype:c}")

            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(common.allequal(a, b))

            # print(self.h5file)
            # Iterate over the next group
            group = self.h5file.get_node(group, "group" + str(rank))

        if common.verbose:
            print()  # This flush the stdout buffer


class CopyTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def test01_copy(self):
        """Checking Array.copy() method."""

        if common.verbose:
            print("\n", "-=" * 30)
            print(f"Running {self.__class__.__name__}.test01_copy...")

        # Create an Array
        arr = np.array([[456, 2], [3, 457]], dtype="int16")
        array1 = self.h5file.create_array(
            self.h5file.root, "array1", arr, "title array1"
        )

        # Copy to another Array
        array2 = array1.copy("/", "array2")

        if self.close:
            if common.verbose:
                print("(closing file version)")
            self._reopen()
            array1 = self.h5file.root.array1
            array2 = self.h5file.root.array2

        if common.verbose:
            print("array1-->", array1.read())
            print("array2-->", array2.read())
            # print("dirs-->", dir(array1), dir(array2))
            print("attrs array1-->", repr(array1.attrs))
            print("attrs array2-->", repr(array2.attrs))

        # Check that all the elements are equal
        self.assertTrue(common.allequal(array1.read(), array2.read()))

        # Assert other properties in array
        self.assertEqual(array1.nrows, array2.nrows)
        self.assertEqual(array1.flavor, array2.flavor)
        self.assertEqual(array1.atom.dtype, array2.atom.dtype)
        self.assertEqual(array1.title, array2.title)

    def test02_copy(self):
        """Checking Array.copy() method (where specified)"""

        if common.verbose:
            print("\n", "-=" * 30)
            print(f"Running {self.__class__.__name__}.test02_copy...")

        # Create an Array
        arr = np.array([[456, 2], [3, 457]], dtype="int16")
        array1 = self.h5file.create_array(
            self.h5file.root, "array1", arr, "title array1"
        )

        # Copy to another Array
        group1 = self.h5file.create_group("/", "group1")
        array2 = array1.copy(group1, "array2")

        if self.close:
            if common.verbose:
                print("(closing file version)")
            self._reopen()
            array1 = self.h5file.root.array1
            array2 = self.h5file.root.group1.array2

        if common.verbose:
            print("array1-->", array1.read())
            print("array2-->", array2.read())
            # print("dirs-->", dir(array1), dir(array2))
            print("attrs array1-->", repr(array1.attrs))
            print("attrs array2-->", repr(array2.attrs))

        # Check that all the elements are equal
        self.assertTrue(common.allequal(array1.read(), array2.read()))

        # Assert other properties in array
        self.assertEqual(array1.nrows, array2.nrows)
        self.assertEqual(array1.flavor, array2.flavor)
        self.assertEqual(array1.atom.dtype, array2.atom.dtype)
        self.assertEqual(array1.title, array2.title)

    def test03_copy(self):
        """Checking Array.copy() method (checking title copying)"""

        if common.verbose:
            print("\n", "-=" * 30)
            print(f"Running {self.__class__.__name__}.test04_copy...")

        # Create an Array
        arr = np.array([[456, 2], [3, 457]], dtype="int16")
        array1 = self.h5file.create_array(
            self.h5file.root, "array1", arr, "title array1"
        )
        # Append some user attrs
        array1.attrs.attr1 = "attr1"
        array1.attrs.attr2 = 2
        # Copy it to another Array
        array2 = array1.copy("/", "array2", title="title array2")

        if self.close:
            if common.verbose:
                print("(closing file version)")
            self._reopen()
            array1 = self.h5file.root.array1
            array2 = self.h5file.root.array2

        # Assert user attributes
        if common.verbose:
            print("title of destination array-->", array2.title)
        self.assertEqual(array2.title, "title array2")

    def test04_copy(self):
        """Checking Array.copy() method (user attributes copied)"""

        if common.verbose:
            print("\n", "-=" * 30)
            print(f"Running {self.__class__.__name__}.test05_copy...")

        # Create an Array
        arr = np.array([[456, 2], [3, 457]], dtype="int16")
        array1 = self.h5file.create_array(
            self.h5file.root, "array1", arr, "title array1"
        )
        # Append some user attrs
        array1.attrs.attr1 = "attr1"
        array1.attrs.attr2 = 2
        # Copy it to another Array
        array2 = array1.copy("/", "array2", copyuserattrs=1)

        if self.close:
            if common.verbose:
                print("(closing file version)")
            self._reopen()
            array1 = self.h5file.root.array1
            array2 = self.h5file.root.array2

        if common.verbose:
            print("attrs array1-->", repr(array1.attrs))
            print("attrs array2-->", repr(array2.attrs))

        # Assert user attributes
        self.assertEqual(array2.attrs.attr1, "attr1")
        self.assertEqual(array2.attrs.attr2, 2)

    def test04b_copy(self):
        """Checking Array.copy() method (user attributes not copied)"""

        if common.verbose:
            print("\n", "-=" * 30)
            print(f"Running {self.__class__.__name__}.test05b_copy...")

        # Create an Array
        arr = np.array([[456, 2], [3, 457]], dtype="int16")
        array1 = self.h5file.create_array(
            self.h5file.root, "array1", arr, "title array1"
        )
        # Append some user attrs
        array1.attrs.attr1 = "attr1"
        array1.attrs.attr2 = 2
        # Copy it to another Array
        array2 = array1.copy("/", "array2", copyuserattrs=0)

        if self.close:
            if common.verbose:
                print("(closing file version)")
            self._reopen()
            array1 = self.h5file.root.array1
            array2 = self.h5file.root.array2

        if common.verbose:
            print("attrs array1-->", repr(array1.attrs))
            print("attrs array2-->", repr(array2.attrs))

        # Assert user attributes
        self.assertEqual(hasattr(array2.attrs, "attr1"), 0)
        self.assertEqual(hasattr(array2.attrs, "attr2"), 0)


class CloseCopyTestCase(CopyTestCase):
    close = 1


class OpenCopyTestCase(CopyTestCase):
    close = 0


class CopyIndexTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def test01_index(self):
        """Checking Array.copy() method with indexes."""

        if common.verbose:
            print("\n", "-=" * 30)
            print(f"Running {self.__class__.__name__}.test01_index...")

        # Create a numpy
        r = np.arange(200, dtype="int32").reshape((100, 2))
        # Save it in an array:
        array1 = self.h5file.create_array(
            self.h5file.root, "array1", r, "title array1"
        )

        # Copy to another array
        array2 = array1.copy(
            "/", "array2", start=self.start, stop=self.stop, step=self.step
        )
        if common.verbose:
            print("array1-->", array1.read())
            print("array2-->", array2.read())
            print("attrs array1-->", repr(array1.attrs))
            print("attrs array2-->", repr(array2.attrs))

        # Check that all the elements are equal
        r2 = r[self.start : self.stop : self.step]
        self.assertTrue(common.allequal(r2, array2.read()))

        # Assert the number of rows in array
        if common.verbose:
            print("nrows in array2-->", array2.nrows)
            print("and it should be-->", r2.shape[0])
        self.assertEqual(r2.shape[0], array2.nrows)

    def test02_indexclosef(self):
        """Checking Array.copy() method with indexes (close file version)"""

        if common.verbose:
            print("\n", "-=" * 30)
            print(f"Running {self.__class__.__name__}.test02_indexclosef...")

        # Create a numpy
        r = np.arange(200, dtype="int32").reshape((100, 2))
        # Save it in an array:
        array1 = self.h5file.create_array(
            self.h5file.root, "array1", r, "title array1"
        )

        # Copy to another array
        array2 = array1.copy(
            "/", "array2", start=self.start, stop=self.stop, step=self.step
        )
        # Close and reopen the file
        self._reopen()
        array1 = self.h5file.root.array1
        array2 = self.h5file.root.array2

        if common.verbose:
            print("array1-->", array1.read())
            print("array2-->", array2.read())
            print("attrs array1-->", repr(array1.attrs))
            print("attrs array2-->", repr(array2.attrs))

        # Check that all the elements are equal
        r2 = r[self.start : self.stop : self.step]
        self.assertTrue(common.allequal(r2, array2.read()))

        # Assert the number of rows in array
        if common.verbose:
            print("nrows in array2-->", array2.nrows)
            print("and it should be-->", r2.shape[0])
        self.assertEqual(r2.shape[0], array2.nrows)


class CopyIndex1TestCase(CopyIndexTestCase):
    start = 0
    stop = 7
    step = 1


class CopyIndex2TestCase(CopyIndexTestCase):
    start = 0
    stop = -1
    step = 1


class CopyIndex3TestCase(CopyIndexTestCase):
    start = 1
    stop = 7
    step = 1


class CopyIndex4TestCase(CopyIndexTestCase):
    start = 0
    stop = 6
    step = 1


class CopyIndex5TestCase(CopyIndexTestCase):
    start = 3
    stop = 7
    step = 1


class CopyIndex6TestCase(CopyIndexTestCase):
    start = 3
    stop = 6
    step = 2


class CopyIndex7TestCase(CopyIndexTestCase):
    start = 0
    stop = 7
    step = 10


class CopyIndex8TestCase(CopyIndexTestCase):
    start = 6
    stop = -1  # Negative values means starting from the end
    step = 1


class CopyIndex9TestCase(CopyIndexTestCase):
    start = 3
    stop = 4
    step = 1


class CopyIndex10TestCase(CopyIndexTestCase):
    start = 3
    stop = 4
    step = 2


class CopyIndex11TestCase(CopyIndexTestCase):
    start = -3
    stop = -1
    step = 2


class CopyIndex12TestCase(CopyIndexTestCase):
    start = -1  # Should point to the last element
    stop = None  # None should mean the last element (including it)
    step = 1


class GetItemTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def test00_single(self):
        """Single element access (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charList
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original first element:", a[0], type(a[0]))
            print("Read first element:", arr[0], type(arr[0]))
        self.assertTrue(common.allequal(a[0], arr[0]))
        self.assertEqual(type(a[0]), type(arr[0]))

    def test01_single(self):
        """Single element access (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalList
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original first element:", a[0], type(a[0]))
            print("Read first element:", arr[0], type(arr[0]))
        self.assertEqual(a[0], arr[0])
        self.assertEqual(type(a[0]), type(arr[0]))

    def test02_range(self):
        """Range element access (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original elements:", a[1:4])
            print("Read elements:", arr[1:4])
        self.assertTrue(common.allequal(a[1:4], arr[1:4]))

    def test03_range(self):
        """Range element access (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original elements:", a[1:4])
            print("Read elements:", arr[1:4])
        self.assertTrue(common.allequal(a[1:4], arr[1:4]))

    def test04_range(self):
        """Range element access, strided (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original elements:", a[1:4:2])
            print("Read elements:", arr[1:4:2])
        self.assertTrue(common.allequal(a[1:4:2], arr[1:4:2]))

    def test05_range(self):
        """Range element access, strided (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original elements:", a[1:4:2])
            print("Read elements:", arr[1:4:2])
        self.assertTrue(common.allequal(a[1:4:2], arr[1:4:2]))

    def test06_negativeIndex(self):
        """Negative Index element access (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original last element:", a[-1])
            print("Read last element:", arr[-1])
        self.assertTrue(common.allequal(a[-1], arr[-1]))

    def test07_negativeIndex(self):
        """Negative Index element access (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original before last element:", a[-2])
            print("Read before last element:", arr[-2])
        if isinstance(a[-2], np.ndarray):
            self.assertTrue(common.allequal(a[-2], arr[-2]))
        else:
            self.assertEqual(a[-2], arr[-2])

    def test08_negativeRange(self):
        """Negative range element access (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original last elements:", a[-4:-1])
            print("Read last elements:", arr[-4:-1])
        self.assertTrue(common.allequal(a[-4:-1], arr[-4:-1]))

    def test09_negativeRange(self):
        """Negative range element access (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        if common.verbose:
            print("Original last elements:", a[-4:-1])
            print("Read last elements:", arr[-4:-1])
        self.assertTrue(common.allequal(a[-4:-1], arr[-4:-1]))


class GI1NATestCase(GetItemTestCase, common.PyTablesTestCase):
    title = "Rank-1 case 1"
    numericalList = np.array([3])
    numericalListME = np.array([3, 2, 1, 0, 4, 5, 6])
    charList = np.array(["3"], "S")
    charListME = np.array(
        ["321", "221", "121", "021", "421", "521", "621"], "S"
    )


class GI1NAOpenTestCase(GI1NATestCase):
    close = 0


class GI1NACloseTestCase(GI1NATestCase):
    close = 1


class GI2NATestCase(GetItemTestCase):
    # A more complex example
    title = "Rank-1,2 case 2"
    numericalList = np.array([3, 4])
    numericalListME = np.array(
        [
            [3, 2, 1, 0, 4, 5, 6],
            [2, 1, 0, 4, 5, 6, 7],
            [4, 3, 2, 1, 0, 4, 5],
            [3, 2, 1, 0, 4, 5, 6],
            [3, 2, 1, 0, 4, 5, 6],
        ]
    )

    charList = np.array(["a", "b"], "S")
    charListME = np.array(
        [
            ["321", "221", "121", "021", "421", "521", "621"],
            ["21", "21", "11", "02", "42", "21", "61"],
            ["31", "21", "12", "21", "41", "51", "621"],
            ["321", "221", "121", "021", "421", "521", "621"],
            ["3241", "2321", "13216", "0621", "4421", "5421", "a621"],
            ["a321", "s221", "d121", "g021", "b421", "5vvv21", "6zxzxs21"],
        ],
        "S",
    )


class GI2NAOpenTestCase(GI2NATestCase):
    close = 0


class GI2NACloseTestCase(GI2NATestCase):
    close = 1


class SetItemTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def test00_single(self):
        """Single element update (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charList
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify a single element of a and arr:
        a[0] = b"b"
        arr[0] = b"b"

        # Get and compare an element
        if common.verbose:
            print("Original first element:", a[0])
            print("Read first element:", arr[0])
        self.assertTrue(common.allequal(a[0], arr[0]))

    def test01_single(self):
        """Single element update (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalList
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        a[0] = 333
        arr[0] = 333

        # Get and compare an element
        if common.verbose:
            print("Original first element:", a[0])
            print("Read first element:", arr[0])
        self.assertEqual(a[0], arr[0])

    def test02_range(self):
        """Range element update (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        a[1:3] = b"xXx"
        arr[1:3] = b"xXx"

        # Get and compare an element
        if common.verbose:
            print("Original elements:", a[1:4])
            print("Read elements:", arr[1:4])
        self.assertTrue(common.allequal(a[1:4], arr[1:4]))

    def test03_range(self):
        """Range element update (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        s = slice(1, 3, None)
        rng = np.arange(a[s].size) * 2 + 3
        rng = rng.reshape(a[s].shape)
        a[s] = rng
        arr[s] = rng

        # Get and compare an element
        if common.verbose:
            print("Original elements:", a[1:4])
            print("Read elements:", arr[1:4])
        self.assertTrue(common.allequal(a[1:4], arr[1:4]))

    def test04_range(self):
        """Range element update, strided (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        s = slice(1, 4, 2)
        a[s] = b"xXx"
        arr[s] = b"xXx"

        # Get and compare an element
        if common.verbose:
            print("Original elements:", a[1:4:2])
            print("Read elements:", arr[1:4:2])
        self.assertTrue(common.allequal(a[1:4:2], arr[1:4:2]))

    def test05_range(self):
        """Range element update, strided (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        s = slice(1, 4, 2)
        rng = np.arange(a[s].size) * 2 + 3
        rng = rng.reshape(a[s].shape)
        a[s] = rng
        arr[s] = rng

        # Get and compare an element
        if common.verbose:
            print("Original elements:", a[1:4:2])
            print("Read elements:", arr[1:4:2])
        self.assertTrue(common.allequal(a[1:4:2], arr[1:4:2]))

    def test06_negativeIndex(self):
        """Negative Index element update (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        s = -1
        a[s] = b"xXx"
        arr[s] = b"xXx"

        # Get and compare an element
        if common.verbose:
            print("Original last element:", a[-1])
            print("Read last element:", arr[-1])
        self.assertTrue(common.allequal(a[-1], arr[-1]))

    def test07_negativeIndex(self):
        """Negative Index element update (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        s = -2
        a[s] = a[s] * 2 + 3
        arr[s] = arr[s] * 2 + 3

        # Get and compare an element
        if common.verbose:
            print("Original before last element:", a[-2])
            print("Read before last element:", arr[-2])
        if isinstance(a[-2], np.ndarray):
            self.assertTrue(common.allequal(a[-2], arr[-2]))
        else:
            self.assertEqual(a[-2], arr[-2])

    def test08_negativeRange(self):
        """Negative range element update (character types)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        s = slice(-4, -1, None)
        a[s] = b"xXx"
        arr[s] = b"xXx"

        # Get and compare an element
        if common.verbose:
            print("Original last elements:", a[-4:-1])
            print("Read last elements:", arr[-4:-1])
        self.assertTrue(common.allequal(a[-4:-1], arr[-4:-1]))

    def test09_negativeRange(self):
        """Negative range element update (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of a and arr:
        s = slice(-3, -1, None)
        rng = np.arange(a[s].size) * 2 + 3
        rng = rng.reshape(a[s].shape)
        a[s] = rng
        arr[s] = rng

        # Get and compare an element
        if common.verbose:
            print("Original last elements:", a[-4:-1])
            print("Read last elements:", arr[-4:-1])
        self.assertTrue(common.allequal(a[-4:-1], arr[-4:-1]))

    def test10_outOfRange(self):
        """Out of range update (numerical types)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen("a")
            arr = self.h5file.root.somearray

        # Modify elements of arr that are out of range:
        s = slice(1, a.shape[0] + 1, None)
        s2 = slice(1, 1000, None)
        rng = np.arange(a[s].size) * 2 + 3
        rng = rng.reshape(a[s].shape)
        a[s] = rng
        rng2 = np.arange(a[s2].size) * 2 + 3
        rng2 = rng2.reshape(a[s2].shape)
        arr[s2] = rng2

        # Get and compare an element
        if common.verbose:
            print("Original last elements:", a[-4:-1])
            print("Read last elements:", arr[-4:-1])
        self.assertTrue(common.allequal(a[-4:-1], arr[-4:-1]))


class SI1NATestCase(SetItemTestCase, common.PyTablesTestCase):
    title = "Rank-1 case 1"
    numericalList = np.array([3])
    numericalListME = np.array([3, 2, 1, 0, 4, 5, 6])
    charList = np.array(["3"], "S")
    charListME = np.array(
        ["321", "221", "121", "021", "421", "521", "621"], "S"
    )


class SI1NAOpenTestCase(SI1NATestCase):
    close = 0


class SI1NACloseTestCase(SI1NATestCase):
    close = 1


class SI2NATestCase(SetItemTestCase):
    # A more complex example
    title = "Rank-1,2 case 2"
    numericalList = np.array([3, 4])
    numericalListME = np.array(
        [
            [3, 2, 1, 0, 4, 5, 6],
            [2, 1, 0, 4, 5, 6, 7],
            [4, 3, 2, 1, 0, 4, 5],
            [3, 2, 1, 0, 4, 5, 6],
            [3, 2, 1, 0, 4, 5, 6],
        ]
    )

    charList = np.array(["a", "b"], "S")
    charListME = np.array(
        [
            ["321", "221", "121", "021", "421", "521", "621"],
            ["21", "21", "11", "02", "42", "21", "61"],
            ["31", "21", "12", "21", "41", "51", "621"],
            ["321", "221", "121", "021", "421", "521", "621"],
            ["3241", "2321", "13216", "0621", "4421", "5421", "a621"],
            ["a321", "s221", "d121", "g021", "b421", "5vvv21", "6zxzxs21"],
        ],
        "S",
    )


class SI2NAOpenTestCase(SI2NATestCase):
    close = 0


class SI2NACloseTestCase(SI2NATestCase):
    close = 1


class GeneratorTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def test00a_single(self):
        """Testing generator access to Arrays, single elements (char)"""

        # Create the array under root and name 'somearray'
        a = self.charList
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        ga = list(a)
        garr = list(arr)
        if common.verbose:
            print("Result of original iterator:", ga)
            print("Result of read generator:", garr)
        self.assertEqual(ga, garr)

    def test00b_me(self):
        """Testing generator access to Arrays, multiple elements (char)"""

        # Create the array under root and name 'somearray'
        a = self.charListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        ga = list(a)
        garr = list(arr)

        if common.verbose:
            print("Result of original iterator:", ga)
            print("Result of read generator:", garr)
        for x_ga, x_garr in zip(ga, garr, strict=False):
            self.assertTrue(common.allequal(x_ga, x_garr))

    def test01a_single(self):
        """Testing generator access to Arrays, single elements (numeric)"""

        # Create the array under root and name 'somearray'
        a = self.numericalList
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        ga = list(a)
        garr = list(arr)
        if common.verbose:
            print("Result of original iterator:", ga)
            print("Result of read generator:", garr)
        self.assertEqual(ga, garr)

    def test01b_me(self):
        """Testing generator access to Arrays, multiple elements (numeric)"""

        # Create the array under root and name 'somearray'
        a = self.numericalListME
        arr = self.h5file.create_array(
            self.h5file.root, "somearray", a, "Some array"
        )

        if self.close:
            self._reopen()
            arr = self.h5file.root.somearray

        # Get and compare an element
        ga = list(a)
        garr = list(arr)
        if common.verbose:
            print("Result of original iterator:", ga)
            print("Result of read generator:", garr)
        for x_ga, x_garr in zip(ga, garr, strict=False):
            self.assertTrue(common.allequal(x_ga, x_garr))


class GE1NATestCase(GeneratorTestCase):
    title = "Rank-1 case 1"
    numericalList = np.array([3])
    numericalListME = np.array([3, 2, 1, 0, 4, 5, 6])
    charList = np.array(["3"], "S")
    charListME = np.array(
        ["321", "221", "121", "021", "421", "521", "621"], "S"
    )


class GE1NAOpenTestCase(GE1NATestCase):
    close = 0


class GE1NACloseTestCase(GE1NATestCase):
    close = 1


class GE2NATestCase(GeneratorTestCase):
    # A more complex example
    title = "Rank-1,2 case 2"
    numericalList = np.array([3, 4])
    numericalListME = np.array(
        [
            [3, 2, 1, 0, 4, 5, 6],
            [2, 1, 0, 4, 5, 6, 7],
            [4, 3, 2, 1, 0, 4, 5],
            [3, 2, 1, 0, 4, 5, 6],
            [3, 2, 1, 0, 4, 5, 6],
        ]
    )

    charList = np.array(["a", "b"], "S")
    charListME = np.array(
        [
            ["321", "221", "121", "021", "421", "521", "621"],
            ["21", "21", "11", "02", "42", "21", "61"],
            ["31", "21", "12", "21", "41", "51", "621"],
            ["321", "221", "121", "021", "421", "521", "621"],
            ["3241", "2321", "13216", "0621", "4421", "5421", "a621"],
            ["a321", "s221", "d121", "g021", "b421", "5vvv21", "6zxzxs21"],
        ],
        "S",
    )


class GE2NAOpenTestCase(GE2NATestCase):
    close = 0


class GE2NACloseTestCase(GE2NATestCase):
    close = 1


class NonHomogeneousTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def test(self):
        """Test for creation of non-homogeneous arrays."""

        # This checks ticket #12.
        self.assertRaises(
            (ValueError, TypeError),
            self.h5file.create_array,
            "/",
            "test",
            [1, [2, 3]],
        )
        self.assertRaises(tb.NoSuchNodeError, self.h5file.remove_node, "/test")


class TruncateTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def test(self):
        """Test for unability to truncate Array objects."""

        array1 = self.h5file.create_array("/", "array1", [0, 2])
        self.assertRaises(TypeError, array1.truncate, 0)


class IndexValidationTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def _arrays(self):
        for shape in ((5,), (5, 3)):
            values = np.arange(np.prod(shape), dtype="i4").reshape(shape)
            for kind in ("array", "carray", "earray"):
                name = f"{kind}_{len(shape)}d"
                create = getattr(self.h5file, f"create_{kind}")
                yield create("/", name, obj=values), values

    def test_invalid_indices(self):
        for array, values in self._arrays():
            cases = [
                (-6, IndexError),
                (-10, IndexError),
                (5, IndexError),
                ([1.2, 2.2], TypeError),
                (np.array([1.2, 2.2]), TypeError),
            ]
            if values.ndim == 2:
                cases.extend(
                    [
                        (([0, 1], -4), IndexError),
                        (([-6, -5], slice(None)), IndexError),
                        ((slice(None), [1.2, 2.2]), TypeError),
                    ]
                )
            for key, error in cases:
                for write in (False, True):
                    with self.subTest(
                        array=array._v_name, key=key, write=write
                    ):
                        array[:] = values
                        with self.assertRaises(error):
                            if write:
                                array[key] = -1
                            else:
                                array[key]
                        np.testing.assert_array_equal(array[:], values)

    def test_unsigned_coordinate_overflow(self):
        for array, values in self._arrays():
            for dtype in ("u8", ">u8"):
                key = np.zeros((values.ndim, 2), dtype=dtype)
                key[0, 0] = np.iinfo(np.uint64).max
                if values.ndim == 1:
                    key = key[0]
                before = key.copy()
                for write in (False, True):
                    with self.subTest(
                        array=array._v_name, dtype=dtype, write=write
                    ):
                        array[:] = values
                        with self.assertRaises(IndexError):
                            if write:
                                array[key] = -1
                            else:
                                array[key]
                        np.testing.assert_array_equal(array[:], values)
                        np.testing.assert_array_equal(key, before)

    def test_valid_indices(self):
        for array, values in self._arrays():
            keys = [
                -5,
                -1,
                0,
                4,
                slice(-10, 10, 2),
                [-5, -1],
                np.array([-5, -1], dtype=">i8"),
                np.array([0, 4], dtype="u8"),
                np.array([0, 4], dtype=">u8"),
                values % 2 == 0,
            ]
            if values.ndim == 1:
                keys.append([])
            for key in keys:
                with self.subTest(array=array._v_name, key=key):
                    array[:] = values
                    expected = values.copy()
                    np.testing.assert_array_equal(array[key], expected[key])
                    expected[key] = -1
                    array[key] = -1
                    np.testing.assert_array_equal(array[:], expected)


class PointSelectionTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def setUp(self):
        super().setUp()
        # Limits for selections
        self.limits = [
            (0, 1),  # just one element
            (20, -10),  # no elements
            (-10, 4),  # several elements
            (0, 10),  # several elements (again)
        ]

        # Create a sample array
        size = np.prod(self.shape)
        nparr = np.arange(size, dtype=np.int32).reshape(self.shape)
        self.nparr = nparr
        self.tbarr = self.h5file.create_array(self.h5file.root, "array", nparr)

    def _coordinate_views(self):
        for negative in (False, True):
            for step in (1, 2):
                for readonly in (False, True):
                    base = np.zeros((len(self.shape), 2 * step), dtype="i8")
                    base[:, 0] = -1 if negative else np.asarray(self.shape) - 1
                    key = base[:, ::step]
                    if len(self.shape) == 1:
                        key = key[0]
                    if readonly:
                        key.flags.writeable = False
                    yield base, key

    def test_coordinate_views_read(self):
        for base, key in self._coordinate_views():
            with self.subTest(key=key, readonly=not key.flags.writeable):
                before = base.copy()
                npkey = key if len(self.shape) == 1 else tuple(key)
                expected = self.nparr[npkey]
                np.testing.assert_array_equal(self.tbarr[key], expected)
                np.testing.assert_array_equal(base, before)

    def test_coordinate_views_write(self):
        for base, key in self._coordinate_views():
            with self.subTest(key=key, readonly=not key.flags.writeable):
                before = base.copy()
                npkey = key if len(self.shape) == 1 else tuple(key)
                expected = self.nparr.copy()
                expected[npkey] = -1
                self.tbarr[key] = -1
                np.testing.assert_array_equal(self.tbarr[:], expected)
                np.testing.assert_array_equal(base, before)

    def test01a_read(self):
        """Test for point-selections (read, boolean keys)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for value1, value2 in self.limits:
            key = (nparr >= value1) & (nparr < value2)
            if common.verbose:
                print("Selection to test:", key)
            a = nparr[key]
            b = tbarr[key]
            self.assertTrue(
                np.all(a == b),
                "NumPy array and PyTables selections does not match.",
            )

    def test01b_read(self):
        """Test for point-selections (read, integer keys)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for value1, value2 in self.limits:
            key = np.where((nparr >= value1) & (nparr < value2))
            if common.verbose:
                print("Selection to test:", key)
            a = nparr[key]
            b = tbarr[key]
            self.assertTrue(
                np.all(a == b),
                "NumPy array and PyTables selections does not match.",
            )

    def test01c_read(self):
        """Test for point-selections (read, float keys)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for value1, value2 in self.limits:
            key = np.where((nparr >= value1) & (nparr < value2))
            if common.verbose:
                print("Selection to test:", key)
            # a = nparr[key]
            fkey = np.array(key, "f4")
            self.assertRaises((IndexError, TypeError), tbarr.__getitem__, fkey)

    def test01d_read(self):
        nparr = self.nparr
        tbarr = self.tbarr

        for key in self.working_keyset:
            if nparr.ndim > 1:
                key = tuple(key)
            if common.verbose:
                print("Selection to test:", key)
            a = nparr[key]
            b = tbarr[key]
            np.testing.assert_array_equal(
                a, b, "NumPy array and PyTables selections does not match."
            )

    def test01e_read(self):
        tbarr = self.tbarr

        for key in self.not_working_keyset:
            if common.verbose:
                print("Selection to test:", key)

            self.assertRaises(IndexError, tbarr.__getitem__, key)

    def test02a_write(self):
        """Test for point-selections (write, boolean keys)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for value1, value2 in self.limits:
            key = (nparr >= value1) & (nparr < value2)
            if common.verbose:
                print("Selection to test:", key)
            s = nparr[key]
            nparr[key] = s * 2
            tbarr[key] = s * 2
            a = nparr[:]
            b = tbarr[:]
            self.assertTrue(
                np.all(a == b),
                "NumPy array and PyTables modifications does not match.",
            )

    def test02b_write(self):
        """Test for point-selections (write, integer keys)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for value1, value2 in self.limits:
            key = np.where((nparr >= value1) & (nparr < value2))
            if common.verbose:
                print("Selection to test:", key)
            s = nparr[key]
            nparr[key] = s * 2
            tbarr[key] = s * 2
            a = nparr[:]
            b = tbarr[:]
            self.assertTrue(
                np.all(a == b),
                "NumPy array and PyTables modifications does not match.",
            )

    def test02c_write(self):
        """Test for point-selections (write, integer values, broadcast)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for value1, value2 in self.limits:
            key = np.where((nparr >= value1) & (nparr < value2))
            if common.verbose:
                print("Selection to test:", key)
            # s = nparr[key]
            nparr[key] = 2  # force a broadcast
            tbarr[key] = 2  # force a broadcast
            a = nparr[:]
            b = tbarr[:]
            self.assertTrue(
                np.all(a == b),
                "NumPy array and PyTables modifications does not match.",
            )


class PointSelection0(PointSelectionTestCase):
    shape = (3,)
    working_keyset = [
        [0, 1],
        [0, -1],
    ]
    not_working_keyset = [
        [0, 3],
        [0, 4],
        [0, -4],
    ]


class PointSelection1(PointSelectionTestCase):
    shape = (5, 3, 3)
    working_keyset = [
        [(0, 0), (0, 1), (0, 0)],
        [(0, 0), (0, -1), (0, 0)],
    ]
    not_working_keyset = [
        [(0, 0), (0, 3), (0, 0)],
        [(0, 0), (0, 4), (0, 0)],
        [(0, 0), (0, -4), (0, 0)],
        [(0, 0), (0, -5), (0, 0)],
    ]


class PointSelection2(PointSelectionTestCase):
    shape = (7, 3)
    working_keyset = [
        [(0, 0), (0, 1)],
        [(0, 0), (0, -1)],
        [(0, 0), (0, -2)],
    ]
    not_working_keyset = [
        [(0, 0), (0, 3)],
        [(0, 0), (0, 4)],
        [(0, 0), (0, -4)],
        [(0, 0), (0, -5)],
    ]


class PointSelection3(PointSelectionTestCase):
    shape = (4, 3, 2, 1)
    working_keyset = [
        [(0, 0), (0, 1), (0, 0), (0, 0)],
        [(0, 0), (0, -1), (0, 0), (0, 0)],
    ]
    not_working_keyset = [
        [(0, 0), (0, 3), (0, 0), (0, 0)],
        [(0, 0), (0, 4), (0, 0), (0, 0)],
        [(0, 0), (0, -4), (0, 0), (0, 0)],
    ]


class PointSelection4(PointSelectionTestCase):
    shape = (1, 3, 2, 5, 6)
    working_keyset = [
        [(0, 0), (0, 1), (0, 0), (0, 0), (0, 0)],
        [(0, 0), (0, -1), (0, 0), (0, 0), (0, 0)],
    ]
    not_working_keyset = [
        [(0, 0), (0, 3), (0, 0), (0, 0), (0, 0)],
        [(0, 0), (0, 4), (0, 0), (0, 0), (0, 0)],
        [(0, 0), (0, -4), (0, 0), (0, 0), (0, 0)],
    ]


class FancySelectionTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def setUp(self):
        super().setUp()

        m, n, o = self.shape

        # The next are valid selections for both NumPy and PyTables
        self.working_keyset = [
            ([1, 3], slice(1, n - 1), 2),
            ([1, 3], slice(1, -1), 2),  # negative stop, positive start
            (slice(0, -1, 2), slice(None), [1, 0]),
            ([1, 3], slice(-100, 100), 2),  # bounds past the ends
            ([m - 1, 1, 3, 2], slice(None), 2),  # unordered lists supported
            ([0, 1, 4, 3], slice(None), 2),  # irregular middle, regular ends
            (slice(m), [n - 1, 1, 0], slice(None)),
            (slice(1, m, 3), slice(1, n), [o - 1, 1, 0]),
            (m - 1, [2, 1], 1),
            (1, 2, 1),  # regular selection
            ([1, 2], -2, -1),  # negative indices
            ([1, -2], 2, -1),  # more negative indices
            ([1, -2], 2, Ellipsis),  # one ellipsis
            (Ellipsis, [1, 2]),  # one ellipsis
            (np.array([1, -2], "i4"), 2, -1),  # array 32-bit instead of list
            (np.array([-1, 2], "i8"), 2, -1),  # array 64-bit instead of list
            [1, 3],  # a single list selects along the first axis
            [m - 1, -3],  # unordered and negative, first axis only
            np.array([2, 0], "i8"),  # array instead of list, first axis only
            # boolean masks on one axis
            (np.arange(m) % 3 == 0, slice(None), 2),
            (np.arange(m) != 1, Ellipsis),
            (slice(None), [False] * (n - 1) + [True], slice(None)),
            (slice(None), 1, np.arange(o) > 0),
            (np.ones(m, dtype=bool), slice(None)),
            np.arange(m) > 1,  # first axis only
            [True] + [False] * (m - 1),
        ]

        # Using booleans instead of ints is deprecated since numpy 1.8
        # Tests for keys that have to support the __index__ attribute
        # self.working_keyset.append(
        #     (False, True),  # equivalent to (0,1) ;-)
        # )

        # Valid selections for NumPy, but not for PyTables (yet)
        # The next should raise an IndexError
        self.not_working_keyset = [
            np.array([False, True], dtype="b1"),  # boolean arrays
            ([True, False, True], 2, 1),  # repeated booleans
            ([1, 2], 2, [1, 2]),  # several lists
            ([], 2, 1),  # empty selections
            ([1, 2], slice(2, 1), 1),  # empty slices
            ([1, 2], slice(-1, 1), 1),
            ([1, 2], slice(100, 200), 1),
            (Ellipsis, [1, 2], Ellipsis),  # several ellipsis
            # Using booleans instead of ints is deprecated since numpy 1.8
            ([False, True]),  # boolean values with incompatible shape
            (slice(None), [True] * (n + 1), 1),
            (np.zeros(m, dtype=bool), 2, 1),  # empty mask
        ]

        # The next should raise an IndexError in both NumPy and PyTables
        self.not_working_oob = [
            ([1, 2], 2, 1000),  # out-of-bounds selections
            ([1, 2], 2000, 1),  # out-of-bounds selections
        ]

        # The next should raise a IndexError in both NumPy and PyTables
        self.not_working_too_many = [
            ([1, 2], 2, 1, 1),
        ]

        # Create a sample array
        nparr = np.empty(self.shape, dtype=np.int32)
        data = np.arange(n * o, dtype=np.int32).reshape(n, o)
        for i in range(m):
            nparr[i] = data * i
        self.nparr = nparr
        self.tbarr = self.h5file.create_array(self.h5file.root, "array", nparr)

    def test_regular_fancy_selection(self):
        """A regular list needs one hyperslab, not one per gap."""
        key = ([0, 2, 4], slice(None), 1)
        selection, reorder, _ = self.tbarr._fancy_selection(key)
        first_axis = [op for op in selection if op[3] == 0]
        self.assertEqual(first_axis, [(0, 3, 2, 0, "AND")])
        self.assertIsNone(reorder)
        np.testing.assert_array_equal(self.tbarr[key], self.nparr[key])

        values = np.arange(self.nparr[key].size).reshape(self.nparr[key].shape)
        self.tbarr[key] = values
        self.nparr[key] = values
        np.testing.assert_array_equal(self.tbarr[:], self.nparr)

    def test01a_read(self):
        """Test for fancy-selections (working selections, read)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for key in self.working_keyset:
            if common.verbose:
                print("Selection to test:", key)
            a = nparr[key]
            b = tbarr[key]
            self.assertEqual(a.shape, b.shape)
            self.assertTrue(
                np.all(a == b),
                "NumPy array and PyTables selections does not match.",
            )

    def test_repeated_indices(self):
        """Repeated indices can be read, but not written."""
        m, _n, o = self.shape
        for key in [
            ([1, 2, 1], 2, 1),
            ([0, 0], slice(None), 1),
            (0, [0, 1, 2, 0]),
            (slice(None), slice(None), [o - 1, 0, -1, 0]),
            (slice(1, m, 2), [2, 2, 0], slice(None)),
            [m - 1, 0, 0, 3],
            np.array([1, 1, 2], "i8"),
        ]:
            with self.subTest(key=key):
                expected = self.nparr[key]
                result = self.tbarr[key]
                self.assertEqual(result.shape, expected.shape)
                np.testing.assert_array_equal(result, expected)
                with self.assertRaisesRegex(IndexError, "repeated values"):
                    self.tbarr[key] = expected
        np.testing.assert_array_equal(self.tbarr[:], self.nparr)

    def test01b_read(self):
        """Test for fancy-selections (not working selections, read)."""

        # nparr = self.nparr
        tbarr = self.tbarr
        for key in self.not_working_keyset:
            if common.verbose:
                print("Selection to test:", key)
            # a = nparr[key]
            self.assertRaises(IndexError, tbarr.__getitem__, key)

    def test01c_read(self):
        """Test for fancy-selections (out-of-bound indexes, read)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for key in self.not_working_oob:
            if common.verbose:
                print("Selection to test:", key)
            self.assertRaises(IndexError, nparr.__getitem__, key)
            self.assertRaises(IndexError, tbarr.__getitem__, key)

    def test01d_read(self):
        """Test for fancy-selections (too many indexes, read)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for key in self.not_working_too_many:
            if common.verbose:
                print("Selection to test:", key)
            # ValueError for numpy 1.6.x and earlier
            # IndexError in numpy > 1.8.0
            self.assertRaises((ValueError, IndexError), nparr.__getitem__, key)
            self.assertRaises(IndexError, tbarr.__getitem__, key)

    def test02a_write(self):
        """Test for fancy-selections (working selections, write)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for key in self.working_keyset:
            if common.verbose:
                print("Selection to test:", key)
            s = nparr[key]
            nparr[key] = s * 2
            tbarr[key] = s * 2
            a = nparr[:]
            b = tbarr[:]
            self.assertTrue(
                np.all(a == b),
                "NumPy array and PyTables modifications does not match.",
            )

    def test02b_write(self):
        """Test for fancy-selections (working selections, write, broadcast)."""

        nparr = self.nparr
        tbarr = self.tbarr
        for key in self.working_keyset:
            if common.verbose:
                print("Selection to test:", key)
            # s = nparr[key]
            nparr[key] = 2  # broadcast value
            tbarr[key] = 2  # broadcast value
            a = nparr[:]
            b = tbarr[:]
            #             if common.verbose:
            #                 print("NumPy modified array:", a)
            #                 print("PyTables modified array:", b)
            self.assertTrue(
                np.all(a == b),
                "NumPy array and PyTables modifications does not match.",
            )


class FancySelection1(FancySelectionTestCase):
    shape = (5, 3, 3)  # Minimum values


class FancySelection2(FancySelectionTestCase):
    # shape = (5, 3, 3)  # Minimum values
    shape = (7, 3, 3)


class FancySelection3(FancySelectionTestCase):
    # shape = (5, 3, 3)  # Minimum values
    shape = (7, 4, 5)


class FancySelection4(FancySelectionTestCase):
    # shape = (5, 3, 3)  # Minimum values
    shape = (5, 3, 10)


class CopyNativeHDF5MDAtom(common.PyTablesTestCase):
    def setUp(self):
        super().setUp()
        filename = common.test_filename("array_mdatom.h5")
        self.h5file = tb.open_file(filename, "r")
        self.arr = self.h5file.root.arr
        self.copy = tempfile.mktemp(".h5")
        self.copyh = tb.open_file(self.copy, mode="w")
        self.arr2 = self.arr.copy(self.copyh.root, newname="arr2")

    def tearDown(self):
        self.h5file.close()
        self.copyh.close()
        Path(self.copy).unlink()
        super().tearDown()

    def test01_copy(self):
        """Checking that native MD atoms are copied as-is"""

        self.assertEqual(self.arr.atom, self.arr2.atom)
        self.assertEqual(self.arr.shape, self.arr2.shape)

    def test02_reopen(self):
        """Checking that native MD atoms are copied as-is (re-open)"""

        self.copyh.close()
        self.copyh = tb.open_file(self.copy, mode="r")
        self.arr2 = self.copyh.root.arr2
        self.assertEqual(self.arr.atom, self.arr2.atom)
        self.assertEqual(self.arr.shape, self.arr2.shape)


class AccessClosedTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def setUp(self):
        super().setUp()

        a = np.zeros((10, 10))
        self.array = self.h5file.create_array(self.h5file.root, "array", a)

    def test_read(self):
        self.h5file.close()
        self.assertRaises(tb.ClosedNodeError, self.array.read)

    def test_getitem(self):
        self.h5file.close()
        self.assertRaises(tb.ClosedNodeError, self.array.__getitem__, 0)

    def test_setitem(self):
        self.h5file.close()
        self.assertRaises(tb.ClosedNodeError, self.array.__setitem__, 0, 0)


class BroadcastTest(common.TempFileMixin, common.PyTablesTestCase):
    def test(self):
        """Test correct broadcasting when the array atom is not scalar."""

        array_shape = (2, 3)
        element_shape = (3,)

        dtype = np.dtype((np.int64, element_shape))
        atom = tb.Atom.from_dtype(dtype)
        h5arr = self.h5file.create_array(
            self.h5file.root, "array", atom=atom, shape=array_shape
        )

        size = np.prod(element_shape)
        nparr = np.arange(size).reshape(element_shape)

        h5arr[0] = nparr
        self.assertTrue(np.all(h5arr[0] == nparr))


class EmptySliceAssignmentTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    def test_empty_slices(self):
        """Assigning to an empty slice does nothing, as in NumPy."""
        data = np.arange(20, dtype="i4").reshape(5, 4)
        keys = (
            slice(3, 1),
            slice(4, 1, 2),
            slice(-1, -3),
            slice(2, 2),
            slice(5, 8),
            (slice(None), slice(3, 1)),
            (0, slice(3, 1)),
        )
        for create in (
            self.h5file.create_array,
            self.h5file.create_carray,
            self.h5file.create_earray,
        ):
            array = create("/", create.__name__, obj=data)
            for key in keys:
                with self.subTest(create=create.__name__, key=key):
                    array[key] = 0
                    np.testing.assert_array_equal(array[:], data)

    def test_wrong_shape(self):
        array = self.h5file.create_array("/", "array", np.arange(5))
        with self.assertRaises(ValueError):
            array[3:1] = [1, 2]


class TestCreateArrayArgs(common.TempFileMixin, common.PyTablesTestCase):
    where = "/"
    name = "array"
    obj = np.array([[1, 2], [3, 4]])
    title = "title"
    byteorder = None
    createparents = False
    atom = tb.Atom.from_dtype(obj.dtype)
    shape = obj.shape

    def test_positional_args(self):
        self.h5file.create_array(self.where, self.name, self.obj, self.title)
        self.h5file.close()

        self.h5file = tb.open_file(self.h5fname)
        ptarr = self.h5file.get_node(self.where, self.name)
        nparr = ptarr.read()

        self.assertEqual(ptarr.title, self.title)
        self.assertEqual(ptarr.shape, self.shape)
        self.assertEqual(ptarr.atom, self.atom)
        self.assertEqual(ptarr.atom.dtype, self.atom.dtype)
        self.assertTrue(common.allequal(self.obj, nparr))

    def test_positional_args_atom_shape(self):
        self.h5file.create_array(
            self.where,
            self.name,
            None,
            self.title,
            self.byteorder,
            self.createparents,
            self.atom,
            self.shape,
        )
        self.h5file.close()

        self.h5file = tb.open_file(self.h5fname)
        ptarr = self.h5file.get_node(self.where, self.name)
        nparr = ptarr.read()

        self.assertEqual(ptarr.title, self.title)
        self.assertEqual(ptarr.shape, self.shape)
        self.assertEqual(ptarr.atom, self.atom)
        self.assertEqual(ptarr.atom.dtype, self.atom.dtype)
        self.assertTrue(common.allequal(np.zeros_like(self.obj), nparr))

    def test_kwargs_obj(self):
        self.h5file.create_array(
            self.where, self.name, title=self.title, obj=self.obj
        )
        self.h5file.close()

        self.h5file = tb.open_file(self.h5fname)
        ptarr = self.h5file.get_node(self.where, self.name)
        nparr = ptarr.read()

        self.assertEqual(ptarr.title, self.title)
        self.assertEqual(ptarr.shape, self.shape)
        self.assertEqual(ptarr.atom, self.atom)
        self.assertEqual(ptarr.atom.dtype, self.atom.dtype)
        self.assertTrue(common.allequal(self.obj, nparr))

    def test_kwargs_atom_shape_01(self):
        ptarr = self.h5file.create_array(
            self.where,
            self.name,
            title=self.title,
            atom=self.atom,
            shape=self.shape,
        )
        ptarr[...] = self.obj
        self.h5file.close()

        self.h5file = tb.open_file(self.h5fname)
        ptarr = self.h5file.get_node(self.where, self.name)
        nparr = ptarr.read()

        self.assertEqual(ptarr.title, self.title)
        self.assertEqual(ptarr.shape, self.shape)
        self.assertEqual(ptarr.atom, self.atom)
        self.assertEqual(ptarr.atom.dtype, self.atom.dtype)
        self.assertTrue(common.allequal(self.obj, nparr))

    def test_kwargs_atom_shape_02(self):
        ptarr = self.h5file.create_array(
            self.where,
            self.name,
            title=self.title,
            atom=self.atom,
            shape=self.shape,
        )
        # ptarr[...] = self.obj
        self.h5file.close()

        self.h5file = tb.open_file(self.h5fname)
        ptarr = self.h5file.get_node(self.where, self.name)
        nparr = ptarr.read()

        self.assertEqual(ptarr.title, self.title)
        self.assertEqual(ptarr.shape, self.shape)
        self.assertEqual(ptarr.atom, self.atom)
        self.assertEqual(ptarr.atom.dtype, self.atom.dtype)
        self.assertTrue(common.allequal(np.zeros_like(self.obj), nparr))

    def test_kwargs_obj_atom(self):
        ptarr = self.h5file.create_array(
            self.where,
            self.name,
            title=self.title,
            obj=self.obj,
            atom=self.atom,
        )
        self.h5file.close()

        self.h5file = tb.open_file(self.h5fname)
        ptarr = self.h5file.get_node(self.where, self.name)
        nparr = ptarr.read()

        self.assertEqual(ptarr.title, self.title)
        self.assertEqual(ptarr.shape, self.shape)
        self.assertEqual(ptarr.atom, self.atom)
        self.assertEqual(ptarr.atom.dtype, self.atom.dtype)
        self.assertTrue(common.allequal(self.obj, nparr))

    def test_kwargs_obj_shape(self):
        ptarr = self.h5file.create_array(
            self.where,
            self.name,
            title=self.title,
            obj=self.obj,
            shape=self.shape,
        )
        self.h5file.close()

        self.h5file = tb.open_file(self.h5fname)
        ptarr = self.h5file.get_node(self.where, self.name)
        nparr = ptarr.read()

        self.assertEqual(ptarr.title, self.title)
        self.assertEqual(ptarr.shape, self.shape)
        self.assertEqual(ptarr.atom, self.atom)
        self.assertEqual(ptarr.atom.dtype, self.atom.dtype)
        self.assertTrue(common.allequal(self.obj, nparr))

    def test_kwargs_obj_atom_shape(self):
        ptarr = self.h5file.create_array(
            self.where,
            self.name,
            title=self.title,
            obj=self.obj,
            atom=self.atom,
            shape=self.shape,
        )
        self.h5file.close()

        self.h5file = tb.open_file(self.h5fname)
        ptarr = self.h5file.get_node(self.where, self.name)
        nparr = ptarr.read()

        self.assertEqual(ptarr.title, self.title)
        self.assertEqual(ptarr.shape, self.shape)
        self.assertEqual(ptarr.atom, self.atom)
        self.assertEqual(ptarr.atom.dtype, self.atom.dtype)
        self.assertTrue(common.allequal(self.obj, nparr))

    def test_kwargs_obj_atom_error(self):
        atom = tb.Atom.from_dtype(np.dtype("complex"))
        # shape = self.shape + self.shape
        self.assertRaises(
            TypeError,
            self.h5file.create_array,
            self.where,
            self.name,
            title=self.title,
            obj=self.obj,
            atom=atom,
        )

    def test_kwargs_obj_shape_error(self):
        # atom = Atom.from_dtype(np.dtype('complex'))
        shape = self.shape + self.shape
        self.assertRaises(
            TypeError,
            self.h5file.create_array,
            self.where,
            self.name,
            title=self.title,
            obj=self.obj,
            shape=shape,
        )

    def test_kwargs_obj_atom_shape_error_01(self):
        atom = tb.Atom.from_dtype(np.dtype("complex"))
        # shape = self.shape + self.shape
        self.assertRaises(
            TypeError,
            self.h5file.create_array,
            self.where,
            self.name,
            title=self.title,
            obj=self.obj,
            atom=atom,
            shape=self.shape,
        )

    def test_kwargs_obj_atom_shape_error_02(self):
        # atom = Atom.from_dtype(numpy.dtype('complex'))
        shape = self.shape + self.shape
        self.assertRaises(
            TypeError,
            self.h5file.create_array,
            self.where,
            self.name,
            title=self.title,
            obj=self.obj,
            atom=self.atom,
            shape=shape,
        )

    def test_kwargs_obj_atom_shape_error_03(self):
        atom = tb.Atom.from_dtype(np.dtype("complex"))
        shape = self.shape + self.shape
        self.assertRaises(
            TypeError,
            self.h5file.create_array,
            self.where,
            self.name,
            title=self.title,
            obj=self.obj,
            atom=atom,
            shape=shape,
        )


class ArrayDefaultTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def check_defaults(self, cases):
        expected = {}
        for i, (atom, shape, byteorder) in enumerate(cases):
            name = f"array{i}"
            self.h5file.create_array(
                "/", name, atom=atom, shape=shape, byteorder=byteorder
            )
            expected[name] = np.broadcast_to(
                np.asarray(atom.dflt, dtype=atom.dtype.base),
                shape + atom.shape,
            )
        for reopen in (False, True):
            if reopen:
                self.h5file.close()
                self.h5file = tb.open_file(self.h5fname)
            for i, (atom, shape, byteorder) in enumerate(cases):
                with self.subTest(atom=atom, shape=shape, reopen=reopen):
                    array = self.h5file.get_node(f"/array{i}")
                    self.assertEqual(array.shape, shape + atom.shape)
                    self.assertEqual(array.dtype, atom.dtype.base)
                    np.testing.assert_array_equal(
                        array.read(), expected[f"array{i}"]
                    )
                    if byteorder is not None:
                        self.assertEqual(array.byteorder, byteorder)

    def test_scalar_defaults(self):
        atoms = [
            tb.BoolAtom(dflt=True),
            tb.Int32Atom(dflt=-7),
            tb.UInt64Atom(dflt=2**63 + 1),
            tb.Float32Atom(dflt=np.nan),
            tb.Float64Atom(dflt=-1.25),
            tb.ComplexAtom(itemsize=16, dflt=2 + 3j),
            tb.StringAtom(4, dflt=b"a\x00b"),
        ]
        self.check_defaults([(atom, (2, 3), None) for atom in atoms])

    def test_shaped_defaults(self):
        values = np.arange(1, 7, dtype="i4").reshape(2, 3)
        atoms = [
            tb.Int32Atom(shape=(2, 3), dflt=values),
            tb.Float64Atom(shape=(2, 3), dflt=-1.5),
            tb.StringAtom(3, shape=(2,), dflt=[b"ab", b"c"]),
        ]
        self.check_defaults([(atom, (2,), None) for atom in atoms])
        np.testing.assert_array_equal(values, [[1, 2, 3], [4, 5, 6]])

    def test_scalar_and_empty_arrays(self):
        self.check_defaults(
            [
                (tb.Int16Atom(dflt=7), shape, None)
                for shape in ((), (0,), (2, 0, 3))
            ]
        )

    def test_disk_byteorder(self):
        self.check_defaults(
            [
                (tb.Float64Atom(dflt=1.25), (2, 3), byteorder)
                for byteorder in ("little", "big")
            ]
        )

    def test_explicit_object_takes_precedence(self):
        values = np.arange(6, dtype="i4").reshape(2, 3)
        atom = tb.Int32Atom(dflt=-7)
        self.h5file.create_array("/", "array", obj=values, atom=atom)
        self.h5file.close()
        self.h5file = tb.open_file(self.h5fname)
        np.testing.assert_array_equal(self.h5file.root.array.read(), values)
        self.assertEqual(atom.dflt, -7)

    def test_constant_broadcast_object(self):
        values = np.broadcast_to(np.array(-3, dtype="i4"), (3, 4))
        self.h5file.create_array("/", "array", obj=values)
        self.h5file.close()
        self.h5file = tb.open_file(self.h5fname)
        np.testing.assert_array_equal(self.h5file.root.array.read(), values)

    def test_fill_does_not_allocate_dataset(self):
        array = self.h5file.create_array(
            "/", "array", atom=tb.Float64Atom(dflt=1.25), shape=(1000000,)
        )
        self.assertEqual(array.size_on_disk, 0)
        np.testing.assert_array_equal(array[:3], [1.25] * 3)
        self.assertEqual(array.size_on_disk, 0)

    def test_constant_object_with_array_datatype(self):
        # Keep a sentinel in the backing allocation so a fill buffer that
        # reads beyond the broadcast value fails deterministically.
        owner = np.array([7, 999], dtype="i4")
        values = np.broadcast_to(owner[:1], (3, 2))
        atom = tb.Int32Atom(shape=(2,))
        tb.Array(self.h5file.root, "array", obj=values, _atom=atom)
        self.h5file.close()
        self.h5file = tb.open_file(self.h5fname)
        np.testing.assert_array_equal(self.h5file.root.array.read(), values)
        self.assertEqual(atom.dflt, 0)


class NumPyConversionTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def test_nonleading_extdim(self):
        data = np.arange(24, dtype="i2").reshape(2, 3, 4)
        array = self.h5file.create_earray(
            "/", "data", atom=tb.Int16Atom(), shape=(2, 0, 4)
        )
        array.append(data)
        self._reopen()
        array = self.h5file.root.data
        np.testing.assert_array_equal(np.array(array), data, strict=True)
        np.testing.assert_array_equal(next(iter(array)), data[:, 0, :])

    def test_scalar_and_empty(self):
        for shape in ((), (0, 3)):
            with self.subTest(shape=shape):
                data = np.zeros(shape, dtype="i2")
                array = self.h5file.create_array("/", f"a{data.ndim}", data)
                np.testing.assert_array_equal(
                    np.asarray(array), data, strict=True
                )

    def test_dtype_and_copy(self):
        data = np.arange(6, dtype="i2").reshape(2, 3)
        array = self.h5file.create_carray("/", "data", obj=data)
        result = np.asarray(array, dtype="f4", copy=True)
        np.testing.assert_array_equal(result, data.astype("f4"), strict=True)
        result[0, 0] = -1
        np.testing.assert_array_equal(array.read(), data)
        with self.assertRaises(ValueError):
            np.asarray(array, copy=False)


class IndependentIteratorTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    def make_array(self, kind, flavor="numpy", nrowsinbuf=2):
        data = np.arange(18).reshape(9, 2)
        name = f"array_{len(self.h5file.root._v_children)}"
        array = getattr(self.h5file, f"create_{kind}")("/", name, obj=data)
        array.flavor = flavor
        array.nrowsinbuf = nrowsinbuf
        return array, data

    def test_self_comparison(self):
        for kind in ("array", "carray", "earray"):
            for flavor in ("numpy", "python"):
                for buffer in (1, 4):
                    with self.subTest(kind=kind, flavor=flavor, buffer=buffer):
                        array, data = self.make_array(kind, flavor, buffer)
                        pairs = list(
                            zip(
                                array.iterrows(), array.iterrows(), strict=True
                            )
                        )
                        self.assertEqual(len(pairs), len(data))
                        for index, (left, right) in enumerate(pairs):
                            np.testing.assert_array_equal(left, data[index])
                            np.testing.assert_array_equal(right, data[index])

    def test_interleaved_ranges(self):
        for kind in ("array", "carray", "earray"):
            with self.subTest(kind=kind):
                array, data = self.make_array(kind)
                odd = array.iterrows(1, 9, 2)
                thirds = array.iterrows(0, 9, 3)
                for left, right in zip((1, 3, 5), (0, 3, 6), strict=True):
                    np.testing.assert_array_equal(next(odd), data[left])
                    self.assertEqual(array.nrow, left)
                    np.testing.assert_array_equal(next(thirds), data[right])
                    self.assertEqual(array.nrow, right)
                np.testing.assert_array_equal(list(odd), data[7:9:2])
                self.assertEqual(list(thirds), [])
                for iterator in (odd, thirds):
                    for _ in range(2):
                        with self.assertRaises(StopIteration):
                            next(iterator)

    def test_nested_iteration(self):
        for kind in ("array", "carray", "earray"):
            with self.subTest(kind=kind):
                array, data = self.make_array(kind)
                observed = [
                    (int(left[0]), int(right[0]))
                    for left in array
                    for right in array
                ]
                expected = [
                    (int(left[0]), int(right[0]))
                    for left in data
                    for right in data
                ]
                self.assertEqual(observed, expected)

    def test_restart_after_partial_iteration(self):
        array, data = self.make_array("array")
        previous = iter(array)
        np.testing.assert_array_equal(next(previous), data[0])
        np.testing.assert_array_equal(list(array), data)
        np.testing.assert_array_equal(list(previous), data[1:])

    def test_direct_next_compatibility(self):
        array, data = self.make_array("array")
        iterator = array.iterrows(1, 9, 2)
        np.testing.assert_array_equal(next(iterator), data[1])
        np.testing.assert_array_equal(next(array), data[3])
        np.testing.assert_array_equal(next(iterator), data[5])

    def test_nonleading_extdim(self):
        data = np.arange(42).reshape(2, 7, 3)
        array = self.h5file.create_earray(
            "/", "nonleading", atom=tb.Int64Atom(), shape=(2, 0, 3)
        )
        array.append(data)
        array.nrowsinbuf = 2
        first, second = iter(array), array.iterrows(2, 7, 2)
        np.testing.assert_array_equal(next(first), data[:, 0, :])
        np.testing.assert_array_equal(
            list(second), data[:, 2:7:2, :].swapaxes(0, 1)
        )
        np.testing.assert_array_equal(
            list(first), data[:, 1:, :].swapaxes(0, 1)
        )

    def test_scalar_and_empty(self):
        scalar = self.h5file.create_array("/", "scalar", obj=np.array(4))
        self.assertEqual(list(zip(scalar, scalar, strict=True)), [(4, 4)])
        empty = self.h5file.create_array("/", "empty", obj=np.empty((0, 2)))
        self.assertEqual(list(zip(empty, empty, strict=True)), [])

    def test_closed_node(self):
        array, _ = self.make_array("array")
        iterator = iter(array)
        next(iterator)
        array._f_close()
        with self.assertRaises(tb.ClosedNodeError):
            next(iterator)


def suite():
    the_suite = common.unittest.TestSuite()

    # The scalar case test should be refined in order to work
    the_suite.addTest(common.make_suite(Basic0DOneTestCase))
    the_suite.addTest(common.make_suite(Basic0DTwoTestCase))
    # the_suite.addTest(make_suite(Basic1DZeroTestCase))
    the_suite.addTest(common.make_suite(Basic1DOneTestCase))
    the_suite.addTest(common.make_suite(Basic1DTwoTestCase))
    the_suite.addTest(common.make_suite(Basic1DThreeTestCase))
    the_suite.addTest(common.make_suite(Basic2DOneTestCase))
    the_suite.addTest(common.make_suite(Basic2DTwoTestCase))
    the_suite.addTest(common.make_suite(Basic10DTestCase))
    # The 32 dimensions case is tested on GroupsArray
    # the_suite.addTest(make_suite(Basic32DTestCase))
    the_suite.addTest(common.make_suite(ReadOutArgumentTests))
    the_suite.addTest(common.make_suite(NumericReadTestCase))
    the_suite.addTest(common.make_suite(NumPyConversionTestCase))
    the_suite.addTest(common.make_suite(SizeOnDiskInMemoryPropertyTestCase))
    the_suite.addTest(common.make_suite(GroupsArrayTestCase))
    the_suite.addTest(common.make_suite(ComplexNotReopenNotEndianTestCase))
    the_suite.addTest(common.make_suite(ComplexReopenNotEndianTestCase))
    the_suite.addTest(common.make_suite(ComplexNotReopenEndianTestCase))
    the_suite.addTest(common.make_suite(ComplexReopenEndianTestCase))
    the_suite.addTest(common.make_suite(CloseCopyTestCase))
    the_suite.addTest(common.make_suite(OpenCopyTestCase))
    the_suite.addTest(common.make_suite(CopyIndex1TestCase))
    the_suite.addTest(common.make_suite(CopyIndex2TestCase))
    the_suite.addTest(common.make_suite(CopyIndex3TestCase))
    the_suite.addTest(common.make_suite(CopyIndex4TestCase))
    the_suite.addTest(common.make_suite(CopyIndex5TestCase))
    the_suite.addTest(common.make_suite(CopyIndex6TestCase))
    the_suite.addTest(common.make_suite(CopyIndex7TestCase))
    the_suite.addTest(common.make_suite(CopyIndex8TestCase))
    the_suite.addTest(common.make_suite(CopyIndex9TestCase))
    the_suite.addTest(common.make_suite(CopyIndex10TestCase))
    the_suite.addTest(common.make_suite(CopyIndex11TestCase))
    the_suite.addTest(common.make_suite(CopyIndex12TestCase))
    the_suite.addTest(common.make_suite(GI1NAOpenTestCase))
    the_suite.addTest(common.make_suite(GI1NACloseTestCase))
    the_suite.addTest(common.make_suite(GI2NAOpenTestCase))
    the_suite.addTest(common.make_suite(GI2NACloseTestCase))
    the_suite.addTest(common.make_suite(SI1NAOpenTestCase))
    the_suite.addTest(common.make_suite(SI1NACloseTestCase))
    the_suite.addTest(common.make_suite(SI2NAOpenTestCase))
    the_suite.addTest(common.make_suite(SI2NACloseTestCase))
    the_suite.addTest(common.make_suite(GE1NAOpenTestCase))
    the_suite.addTest(common.make_suite(GE1NACloseTestCase))
    the_suite.addTest(common.make_suite(GE2NAOpenTestCase))
    the_suite.addTest(common.make_suite(GE2NACloseTestCase))
    the_suite.addTest(common.make_suite(NonHomogeneousTestCase))
    the_suite.addTest(common.make_suite(TruncateTestCase))
    the_suite.addTest(common.make_suite(FancySelection1))
    the_suite.addTest(common.make_suite(FancySelection2))
    the_suite.addTest(common.make_suite(FancySelection3))
    the_suite.addTest(common.make_suite(FancySelection4))
    the_suite.addTest(common.make_suite(IndexValidationTestCase))
    the_suite.addTest(common.make_suite(PointSelection0))
    the_suite.addTest(common.make_suite(PointSelection1))
    the_suite.addTest(common.make_suite(PointSelection2))
    the_suite.addTest(common.make_suite(PointSelection3))
    the_suite.addTest(common.make_suite(PointSelection4))
    the_suite.addTest(common.make_suite(CopyNativeHDF5MDAtom))
    the_suite.addTest(common.make_suite(AccessClosedTestCase))
    the_suite.addTest(common.make_suite(TestCreateArrayArgs))
    the_suite.addTest(common.make_suite(BroadcastTest))
    the_suite.addTest(common.make_suite(EmptySliceAssignmentTestCase))
    the_suite.addTest(common.make_suite(ArrayDefaultTestCase))

    the_suite.addTest(common.make_suite(IndependentIteratorTestCase))

    return the_suite


if __name__ == "__main__":
    print_versions()
    common.parse_argv(sys.argv)
    common.unittest.main(defaultTest="suite")
