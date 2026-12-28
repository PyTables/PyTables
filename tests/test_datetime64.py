"""Unit test for the datetime64 arrays."""

import sys
import datetime
import unittest.mock

import numpy as np

import tables as tb
from tests import common
from tables.utils import print_versions
from tables.scripts import ptrepack

UNITS = [
    "Y",
    "M",
    "W",
    "D",
    "h",
    "m",
    "s",
    "ms",
    "us",
    "ns",
    "ps",
    "fs",
    "as",
    "25s",
]


def sample(unit):
    """Return NaT, both ends of the range and values around the epoch."""
    imax = np.iinfo(np.int64).max
    ints = [-imax - 1, -imax, -1, 0, 1, 2**31, imax]
    return np.array(ints, dtype="int64").view(f"datetime64[{unit}]")


NAT = np.datetime64("NaT", "s")
DATES = np.array(
    ["1850-01-01", "NaT", "1969-12-31", "2038-01-20", "2100-01-01"],
    dtype="datetime64[ns]",
)


class DateTime64AtomTestCase(common.PyTablesTestCase):
    def test_unit(self):
        for unit in UNITS:
            with self.subTest(unit=unit):
                atom = tb.DateTime64Atom(unit)
                self.assertEqual(atom.unit, unit)
                self.assertEqual(atom.dtype, np.dtype(f"datetime64[{unit}]"))
                self.assertEqual(atom, tb.Atom.from_dtype(atom.dtype))
                self.assertEqual(atom, tb.Atom.from_sctype(atom.dtype.str))
                self.assertEqual(atom, atom.copy())

    def test_unit_is_normalized(self):
        self.assertEqual(tb.DateTime64Atom("s/10").unit, "100ms")

    def test_unit_is_mandatory(self):
        with self.assertRaises(TypeError):
            tb.DateTime64Atom()
        with self.assertRaisesRegex(ValueError, "invalid datetime unit"):
            tb.Atom.from_dtype(np.dtype("datetime64"))
        for args in (("datetime",), ("datetime", 8)):
            with self.assertRaisesRegex(ValueError, "constructor"):
                tb.Atom.from_kind(*args)
        with self.assertRaisesRegex(ValueError, "constructor"):
            tb.Atom.from_type("datetime64")

    def test_invalid_unit(self):
        for unit in ("", "generic", "foo", "0s", "s],i4,M8[s", None, 1):
            with (
                self.subTest(unit=unit),
                self.assertRaisesRegex(ValueError, "invalid datetime"),
            ):
                tb.DateTime64Atom(unit)

    def test_default(self):
        atom = tb.DateTime64Atom("s")
        self.assertEqual(atom.dflt, np.datetime64(0, "s"))
        for dflt in (
            np.datetime64("2100-01-01"),
            datetime.date(2100, 1, 1),
            datetime.datetime(2100, 1, 1),
            4_102_444_800,
        ):
            with self.subTest(dflt=dflt):
                atom = tb.DateTime64Atom("s", dflt=dflt)
                self.assertEqual(atom.dflt, np.datetime64("2100-01-01"))
                self.assertEqual(atom.dflt.dtype, "datetime64[s]")
        self.assertTrue(np.isnat(tb.DateTime64Atom("s", dflt=NAT).dflt))

    def test_comparison(self):
        atom = tb.DateTime64Atom("s", shape=2, dflt=NAT)
        self.assertEqual(atom, tb.DateTime64Atom("s", 2, NAT))
        self.assertNotEqual(atom, tb.DateTime64Atom("s", 2))
        self.assertNotEqual(atom, tb.DateTime64Atom("s", dflt=NAT))
        self.assertNotEqual(atom, tb.DateTime64Atom("ms", 2, NAT))
        self.assertNotEqual(tb.DateTime64Atom("s"), tb.Int64Atom())
        self.assertNotEqual(tb.Int64Atom(), tb.DateTime64Atom("s"))

    def test_table_columns(self):
        """Columns are refused with a clear message."""
        dtype = np.dtype("datetime64[s]")
        with self.assertRaisesRegex(NotImplementedError, "not supported yet"):
            tb.Col.from_dtype(dtype)
        with self.assertRaisesRegex(NotImplementedError, "not supported yet"):
            tb.description.descr_from_dtype(np.dtype([("time", dtype)]))


class DateTime64ArrayTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def check(self, node, expected):
        """Check the atom and the data, bit by bit."""
        self.assertIsInstance(node.atom, tb.DateTime64Atom)
        self.assertEqual(node.dtype, expected.dtype)
        data = node[...]
        self.assertEqual(data.dtype, expected.dtype)
        self.assertEqual(data.shape, expected.shape)
        self.assertEqual(data.tobytes(), expected.tobytes())

    def create_all(self, data, **kwargs):
        """Create an array of each class that supports slicing."""
        self.h5file.create_array("/", "array", data, **kwargs)
        self.h5file.create_carray("/", "carray", obj=data, **kwargs)
        self.h5file.create_earray("/", "earray", obj=data, **kwargs)
        return ["array", "carray", "earray"]

    def test_units(self):
        for unit in UNITS:
            data = sample(unit)
            self.h5file.create_group("/", f"u{unit}")
            where = f"/u{unit}"
            self.h5file.create_array(where, "array", data)
            self.h5file.create_carray(where, "carray", obj=data)
            self.h5file.create_earray(where, "earray", obj=data)
            self.h5file.create_vlarray(where, "vlarray", obj=data)
        self._reopen()
        for unit in UNITS:
            data = sample(unit)
            group = self.h5file.root[f"u{unit}"]
            for name in ("array", "carray", "earray"):
                with self.subTest(unit=unit, name=name):
                    self.check(group[name], data)
            with self.subTest(unit=unit, name="vlarray"):
                row = group.vlarray[0]
                self.assertEqual(row.dtype, data.dtype)
                self.assertEqual(row.tobytes(), data.tobytes())

    def test_disk_format(self):
        """Values are plain integers, and the unit is a system attribute."""
        self.create_all(DATES)
        self.h5file.create_vlarray("/", "vlarray", obj=DATES)
        for node in self.h5file.root:
            with self.subTest(name=node.name):
                self.assertEqual(node.attrs.DATETIME_UNIT, "ns")
                self.assertIn("DATETIME_UNIT", node.attrs._f_list("sys"))
                # Readers that do not know the attribute get the integers.
                del node.attrs.DATETIME_UNIT
        self._reopen()
        for node in self.h5file.root:
            with self.subTest(name=node.name):
                self.assertEqual(node.atom.type, "int64")
                data = node[0] if node.name == "vlarray" else node[:]
                np.testing.assert_array_equal(data, DATES.view("int64"))

    def test_byteorder(self):
        for byteorder in ("little", "big"):
            # create_array() may swap the bytes of the input in place.
            create_array = self.h5file.create_array
            create_array(
                "/", f"array_{byteorder}", DATES.copy(), byteorder=byteorder
            )
            for name in ("carray", "earray"):
                create = getattr(self.h5file, f"create_{name}")
                create(
                    "/", f"{name}_{byteorder}", obj=DATES, byteorder=byteorder
                )
        swapped = DATES.astype(DATES.dtype.newbyteorder("S"))
        self.h5file.create_array("/", "swapped", swapped)
        self._reopen()
        for node in self.h5file.root:
            with self.subTest(name=node.name):
                if node.name != "swapped":
                    self.assertEqual(node.byteorder, node.name.split("_")[1])
                else:
                    self.assertNotEqual(node.byteorder, sys.byteorder)
                self.check(node, DATES)

    def test_filters(self):
        data = DATES.repeat(5000)
        for complib in ("zlib", "blosc", "blosc2"):
            with self.subTest(complib=complib):
                filters = tb.Filters(complevel=5, complib=complib)
                self.h5file.create_carray(
                    "/", complib, obj=data, filters=filters
                )
        self._reopen()
        for node in self.h5file.root:
            with self.subTest(complib=node.name):
                self.check(node, data)
                np.testing.assert_array_equal(node[7:24000:3], data[7:24000:3])

    def test_least_significant_digit(self):
        """Quantization is only for floating point data."""
        filters = tb.Filters(1, least_significant_digit=1)
        self.h5file.create_carray("/", "carray", obj=DATES, filters=filters)
        self._reopen()
        self.check(self.h5file.root.carray, DATES)

    def test_scalar(self):
        self.h5file.create_array("/", "scalar", DATES[0])
        self._reopen()
        value = self.h5file.root.scalar[()]
        self.assertEqual(value, DATES[0])
        self.assertEqual(value.dtype, DATES.dtype)

    def test_read(self):
        """Every way of reading returns datetimes."""
        data = np.resize(DATES, (20, 5)).copy()
        mask = data > np.datetime64("2000-01-01")
        for name in self.create_all(data):
            node = self.h5file.root[name]
            with self.subTest(name=name):
                out = np.empty_like(data)
                node.read(out=out)
                for result, expected in (
                    (out, data),
                    (node.read(2, 15, 3), data[2:15:3]),
                    (node[3], data[3]),
                    (node[3, 0], data[3, 0]),
                    (node[1:9:2, ::2], data[1:9:2, ::2]),
                    (node[[5, 1, 7]], data[[5, 1, 7]]),
                    (node[mask], data[mask]),
                    (np.array(list(node)), data),
                ):
                    self.assertEqual(result.dtype, data.dtype)
                    np.testing.assert_array_equal(result, expected)

    def test_write(self):
        """Every way of writing accepts datetimes."""
        data = np.resize(DATES, (20, 5)).copy()
        mask = data > np.datetime64("2000-01-01")
        value = np.datetime64("1900-01-01")
        for name in self.create_all(data):
            node = self.h5file.root[name]
            with self.subTest(name=name):
                expected = data.copy()
                for array in (node, expected):
                    array[0] = DATES[::-1]
                    array[1, 1] = value
                    array[2:6, ::2] = NAT
                    array[[9, 7]] = data[:2]
                    array[mask] = value
                self.check(node, expected)

    def test_append(self):
        earray = self.h5file.create_earray(
            "/", "earray", tb.DateTime64Atom("ns"), shape=(0,)
        )
        vlarray = self.h5file.create_vlarray(
            "/", "vlarray", tb.DateTime64Atom("ns")
        )
        earray.append(DATES)
        vlarray.append(DATES[:2])
        self._reopen("a")
        self.h5file.root.earray.append(DATES[:2])
        vlarray = self.h5file.root.vlarray
        vlarray.append([])
        vlarray.append(DATES)
        vlarray[0] = DATES[2:4]
        self._reopen()
        self.check(self.h5file.root.earray, np.concatenate([DATES, DATES[:2]]))
        rows = self.h5file.root.vlarray[:]
        for row, expected in zip(
            rows, (DATES[2:4], DATES[:0], DATES), strict=True
        ):
            self.assertEqual(row.dtype, DATES.dtype)
            np.testing.assert_array_equal(row, expected)

    def test_multidimensional_atom(self):
        atom = tb.DateTime64Atom("ns", shape=(5,), dflt=NAT)
        self.h5file.create_carray("/", "carray", atom, shape=(3,))[1] = DATES
        self.h5file.create_earray("/", "earray", atom, (0,)).append([DATES])
        self.h5file.create_vlarray("/", "vlarray", atom).append([DATES] * 2)
        self._reopen()
        expected = np.full((3, 5), "NaT", dtype=DATES.dtype)
        expected[1] = DATES
        root = self.h5file.root
        np.testing.assert_array_equal(root.carray[:], expected)
        np.testing.assert_array_equal(root.earray[:], [DATES])
        np.testing.assert_array_equal(root.vlarray[0], [DATES] * 2)
        for node in root:
            self.assertEqual(node.atom.unit, "ns")
            self.assertEqual(node.atom.shape, (5,))

    def test_default(self):
        create_carray = self.h5file.create_carray
        create_carray("/", "epoch", tb.DateTime64Atom("s"), (2,))
        for i, dflt in enumerate([NAT, *DATES[[0, -1]]]):
            atom = tb.DateTime64Atom("s", dflt=dflt)
            create_carray("/", f"carray{i}", atom, (2,))
            create_carray("/", f"big{i}", atom, (2,), byteorder="big")
            self.h5file.create_array("/", f"array{i}", atom=atom, shape=(2,))
        self._reopen()
        root = self.h5file.root
        self.assertEqual(root.epoch.atom, tb.DateTime64Atom("s"))
        self.check(root.epoch, np.zeros(2, "datetime64[s]"))
        for i, dflt in enumerate([NAT, *DATES[[0, -1]]]):
            atom = tb.DateTime64Atom("s", dflt=dflt)
            expected = np.full(2, atom.dflt)
            for name in ("carray", "big", "array"):
                with self.subTest(name=name, dflt=dflt):
                    self.check(root[f"{name}{i}"], expected)
                    self.assertEqual(root[f"{name}{i}"].atom, atom)

    def test_exact_conversion(self):
        """Values in other units are converted if nothing is lost."""
        atom = tb.DateTime64Atom("ms")
        earray = self.h5file.create_earray("/", "earray", atom, (0,))
        earray.append(DATES)
        earray.append(DATES.astype("datetime64[D]"))
        earray.append([datetime.datetime(1850, 1, 1, microsecond=5000)])
        earray.append(np.array([0], dtype="int64"))
        earray[1] = np.datetime64("2000")
        earray[2] = NAT
        expected = np.concatenate(
            [
                DATES.astype("datetime64[ms]"),
                DATES.astype("datetime64[ms]"),
                np.array(["1850-01-01T00:00:00.005", 0], "datetime64[ms]"),
            ]
        )
        expected[1:3] = ["2000", "NaT"]
        self.check(earray, expected)

    def check_refused(self, unit, value, exception):
        """Check that the value is refused by every way of writing it."""
        atom = tb.DateTime64Atom(unit)
        with self.assertRaises(exception):
            tb.DateTime64Atom(unit, dflt=value)
        carray = self.h5file.create_carray("/", "carray", atom, (1,))
        earray = self.h5file.create_earray("/", "earray", atom, (0,))
        vlarray = self.h5file.create_vlarray("/", "vlarray", atom)
        vlarray.append([0])
        with self.assertRaises(exception):
            carray[:] = value
        with self.assertRaises(exception):
            earray.append(value)
        with self.assertRaises(exception):
            vlarray.append(value)
        with self.assertRaises(exception):
            vlarray[0] = value
        self.check(carray, np.zeros(1, atom.dtype))
        self.assertEqual(earray.nrows, 0)
        self.assertEqual(vlarray.nrows, 1)
        for node in (carray, earray, vlarray):
            node.remove()

    def test_lossy_conversion(self):
        """NumPy truncates or wraps around these values silently."""
        day9999 = np.datetime64("9999-12-31")
        nanosecond = np.datetime64("2024-01-01T00:00:00.123456789")
        for unit, value in (
            ("D", np.array(["2024-01-01T12"], dtype="datetime64[h]")),
            ("D", [datetime.datetime(2024, 1, 1, 12)]),
            ("us", [nanosecond]),
            ("ns", np.array([day9999])),
            ("ns", [datetime.datetime(9999, 12, 31)]),
            # NumPy would look for a common unit in these ones.
            ("ns", [day9999, nanosecond]),
            ("ns", np.array([day9999, nanosecond], dtype="object")),
            # The factor between the units overflows.
            ("as", np.array([1], dtype="datetime64[W]")),
            ("s", np.array([2**63], dtype="uint64")),
        ):
            with self.subTest(unit=unit, value=value):
                self.check_refused(unit, value, ValueError)

    def test_unsupported_types(self):
        """NumPy converts these ones, but the results may be wrong."""
        for value in (
            np.array([5], dtype="timedelta64[h]"),
            [np.timedelta64(5, "h")],
            [np.timedelta64(5, "h"), np.datetime64(0, "s")],
            [datetime.timedelta(hours=5)],
            ["2024-01-01"],
            ["9999-12-31", "2024-01-01T00:00:00.123456789"],
            np.array(["2024-01-01T00:00:00.123456789000"]),
            np.array(["2024-01-01"], dtype="object"),
            [1_704_110_400.5],  # e.g. from time.time()
            [1.0],
            [True],
            [2**64],
        ):
            with self.subTest(value=value):
                self.check_refused("s", value, TypeError)

    def test_create_from_list(self):
        """The common unit found by NumPy has to be suitable."""
        dates = [np.datetime64("2024", "Y"), np.datetime64(1, "ns")]
        array = self.h5file.create_array("/", "dates", dates)
        array.flavor = "numpy"
        self.check(array, np.array(dates, dtype="datetime64[ns]"))
        dates[0] = np.datetime64("9999", "Y")
        create_array = self.h5file.create_array
        create_carray = self.h5file.create_carray
        with self.assertRaisesRegex(ValueError, "exactly"):
            create_array("/", "array", dates)
        with self.assertRaisesRegex(ValueError, "exactly"):
            create_carray("/", "carray", obj=dates)

    def test_nanoseconds_of_datetime_subclass(self):
        """The nanoseconds of the pandas timestamps are not lost."""

        class Timestamp(datetime.datetime):
            def to_datetime64(self):
                return np.datetime64(self, "ns") + np.timedelta64(789, "ns")

        value = Timestamp(2024, 1, 1, microsecond=123456)
        expected = np.array(["2024-01-01T00:00:00.123456789"], "M8[ns]")
        atom = tb.DateTime64Atom("ns", dflt=value)
        self.assertEqual(atom.dflt, expected[0])
        earray = self.h5file.create_earray("/", "earray", atom, (0,))
        earray.append([value])
        self.check(earray, expected)
        with self.assertRaisesRegex(ValueError, "exactly"):
            tb.DateTime64Atom("us", dflt=value)

    def test_python_flavor(self):
        """NumPy converts the finest units to integers."""
        for unit, first in (("us", datetime.datetime(1850, 1, 1)), ("ns", 5)):
            with self.subTest(unit=unit):
                data = [first, None]
                atom = tb.DateTime64Atom(unit)
                carray = self.h5file.create_carray("/", unit, atom, (2,))
                carray.flavor = "python"
                carray[:] = data
                self._reopen("a")
                self.assertEqual(self.h5file.root[unit][:], data)

    def create_python_flavor(self):
        """Create arrays with python flavor, and return their contents."""
        expected = {}
        for unit in ("ns", "us", "s", "D"):
            for suffix, data in (
                ("", DATES[[0, 4]]),
                ("_nat", DATES),
                ("_scalar", DATES[4]),
            ):
                data = np.asarray(data.astype(f"datetime64[{unit}]"))
                name = f"{unit}{suffix}"
                obj = list(data) if data.shape else data
                node = self.h5file.create_array("/", f"array_{name}", obj)
                node.flavor = "python"
                expected[node.name] = data
                if not data.shape:
                    continue
                for kind in ("carray", "earray", "vlarray"):
                    create = getattr(self.h5file, f"create_{kind}")
                    node = create("/", f"{kind}_{name}", obj=list(data))
                    node.flavor = "python"
                    expected[node.name] = data
        return expected

    def check_python_flavor(self, group, expected):
        """Check the arrays returned by `create_python_flavor()`."""
        for name, data in expected.items():
            with self.subTest(name=name):
                node = group[name]
                self.assertEqual(node.flavor, "python")
                self.assertEqual(node.atom, tb.Atom.from_dtype(data.dtype))
                node.flavor = "numpy"
                if name.startswith("vlarray"):
                    np.testing.assert_array_equal(node[0], data)
                else:
                    self.check(node, data)

    def test_copy_python_flavor(self):
        expected = self.create_python_flavor()
        fname = self._getTempFileName()
        self.h5file.create_group("/", "copies")
        self.h5file.create_group("/", "slices")
        for name in expected:
            node = self.h5file.root[name]
            node.copy("/copies", name)
            self.assertEqual(node.flavor, "python")
            if name.startswith("array") and node.shape:
                copy = node.copy("/slices", name, start=1, step=2)
                copy.flavor = "numpy"
                self.check(copy, expected[name][1::2])
        self.h5file.copy_file(fname)
        self._reopen("a")
        self.check_python_flavor(self.h5file.root.copies, expected)
        try:
            with tb.open_file(fname, "a") as h5file:
                self.check_python_flavor(h5file.root, expected)
        finally:
            common.Path(fname).unlink()

    def test_ptrepack_python_flavor(self):
        expected = self.create_python_flavor()
        self.h5file.close()
        fname = self._getTempFileName()
        for options in ([], ["--complevel=1"], ["--dont-copy-userattrs"]):
            argv = ["ptrepack", "--overwrite", *options]
            argv += [f"{self.h5fname}:/", f"{fname}:/"]
            with unittest.mock.patch.object(sys, "argv", argv):
                ptrepack.main()
            try:
                with (
                    tb.open_file(fname, "a") as h5file,
                    self.subTest(options=options),
                ):
                    self.check_python_flavor(h5file.root, expected)
            finally:
                common.Path(fname).unlink()

    def test_copy(self):
        self.create_all(DATES)
        self.h5file.create_vlarray("/", "vlarray", obj=DATES)
        fname = self._getTempFileName()
        self.h5file.create_group("/", "copies")
        for node in self.h5file.root._f_list_nodes("Leaf"):
            node.attrs.user = 1
            node.copy("/copies", node.name)
        self.h5file.copy_file(fname)
        self._reopen()
        try:
            with tb.open_file(fname) as h5file:
                for root in (self.h5file.root.copies, h5file.root):
                    for name in ("array", "carray", "earray"):
                        self.check(root[name], DATES)
                        self.assertEqual(root[name].attrs.user, 1)
                    self.assertEqual(root.vlarray.atom.unit, "ns")
                    np.testing.assert_array_equal(root.vlarray[0], DATES)
        finally:
            common.Path(fname).unlink()

    def test_copy_attributes(self):
        """The unit of an array is not copied to unrelated arrays."""
        dates = self.h5file.create_array("/", "dates", DATES)
        ints = self.h5file.create_array("/", "ints", [1, 2])
        dates.attrs._f_copy(ints)
        self._reopen()
        np.testing.assert_array_equal(self.h5file.root.ints[:], [1, 2])

    def test_without_system_attributes(self):
        """Data would be meaningless without the unit, so it is kept."""
        self._reopen("w", pytables_sys_attrs=False)
        self.create_all(DATES)
        for kwargs in ({}, {"pytables_sys_attrs": False}):
            self._reopen(**kwargs)
            for node in self.h5file.root:
                with self.subTest(name=node._v_name, **kwargs):
                    self.check(node, DATES)

    def test_invalid_unit_on_disk(self):
        """Fall back to integers, like the versions without support."""
        for i, unit in enumerate(["foo", "generic", "0s", 1]):
            node = self.h5file.create_array("/", f"a{i}", DATES)
            node.attrs.DATETIME_UNIT = unit
        self._reopen()
        for i in range(4):
            with self.assertWarnsRegex(tb.DataTypeWarning, "as integers"):
                node = self.h5file.root[f"a{i}"]
            np.testing.assert_array_equal(node[:], DATES.view("int64"))

    def test_unit_in_other_types(self):
        """The attribute only has a meaning for 64-bit integers."""
        data = np.array([1.5, 2.5])
        node = self.h5file.create_array("/", "floats", data)
        node.attrs.DATETIME_UNIT = "ns"
        self._reopen()
        np.testing.assert_array_equal(self.h5file.root.floats[:], data)

    def test_undo(self):
        self.h5file.enable_undo()
        self.h5file.create_array("/", "array", DATES)
        self.h5file.undo()
        self.h5file.redo()
        self.check(self.h5file.root.array, DATES)


def suite():
    """Return a test suite consisting of all the test cases in the module."""

    the_suite = common.unittest.TestSuite()
    the_suite.addTest(common.make_suite(DateTime64AtomTestCase))
    the_suite.addTest(common.make_suite(DateTime64ArrayTestCase))
    return the_suite


if __name__ == "__main__":
    print_versions()
    common.parse_argv(sys.argv)
    common.unittest.main(defaultTest="suite")
