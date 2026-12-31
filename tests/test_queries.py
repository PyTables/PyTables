"""Test module for queries on datasets."""

import re
import sys
import warnings
import functools

import numpy as np

import tables as tb
from tests import common
from tables.utils import print_versions

# Data parameters
# ---------------
row_period = 50
"""Maximum number of unique rows before they start cycling."""
md_shape = (2, 2)
"""Shape of multidimensional fields."""

_maxnvalue = row_period + np.prod(md_shape, dtype=tb.utils.SizeType) - 1
_strlen = int(np.log10(_maxnvalue - 1)) + 1

str_format = f"0{_strlen}d"
"""Format of string values."""

SMALL_BLOCKSIZES = (300, 60, 20, 5)
# SMALL_BLOCKSIZES = (512, 128, 32, 4)   # for manual testing only
"""Sensible parameters for indexing with small blocksizes."""


# Type information
# ----------------
type_info = {
    "bool": (np.bool_, bool),
    "int8": (np.int8, int),
    "uint8": (np.uint8, int),
    "int16": (np.int16, int),
    "uint16": (np.uint16, int),
    "int32": (np.int32, int),
    "uint32": (np.uint32, int),
    "int64": (np.int64, int),
    "uint64": (np.uint64, int),
    "float32": (np.float32, float),
    "float64": (np.float64, float),
    "complex64": (np.complex64, complex),
    "complex128": (np.complex128, complex),
    "time32": (np.int32, int),
    "time64": (np.float64, float),
    "enum": (np.uint8, int),  # just for these tests
    "string": (f"S{_strlen}", np.bytes_),  # just for these tests
}
"""NumPy and Numexpr type for each PyTables type that will be tested."""

# globals dict for eval()
func_info = {
    "log10": np.log10,
    "log": np.log,
    "exp": np.exp,
    "abs": np.abs,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
}
"""functions and NumPy.ufunc() for each function that will be tested."""


if hasattr(np, "float16"):
    type_info["float16"] = (np.float16, float)
# if hasattr(numpy, 'float96'):
#    type_info['float96'] = (np.float96, float)
# if hasattr(numpy, 'float128'):
#    type_info['float128'] = (np.float128, float)
# if hasattr(numpy, 'complex192'):
#    type_info['complex192'] = (np.complex192, complex)
# if hasattr(numpy, 'complex256'):
#    type_info['complex256'] = (np.complex256, complex)

sctype_from_type = {type_: info[0] for (type_, info) in type_info.items()}
"""Maps PyTables types to NumPy scalar types."""
nxtype_from_type = {type_: info[1] for (type_, info) in type_info.items()}
"""Maps PyTables types to Numexpr types."""

heavy_types = frozenset(["uint8", "int16", "uint16", "float32", "complex64"])
"""PyTables types to be tested only in heavy mode."""

enum = tb.Enum({f"n{i}": i for i in range(_maxnvalue)})
"""Enumerated type to be used in tests."""


# Table description
# -----------------
def append_columns(classdict, shape=()):
    """Append a ``Col`` of each PyTables data type to the `classdict`.

    A column of a certain TYPE gets called ``c_TYPE``.  The number of
    added columns is returned.

    """
    heavy = common.heavy
    for itype, type_ in enumerate(sorted(type_info)):
        if not heavy and type_ in heavy_types:
            continue  # skip heavy type in non-heavy mode
        colpos = itype + 1
        colname = f"c_{type_}"
        if type_ == "enum":
            base = tb.Atom.from_sctype(sctype_from_type[type_])
            col = tb.EnumCol(enum, enum(0), base, shape=shape, pos=colpos)
        else:
            sctype = sctype_from_type[type_]
            dtype = np.dtype((sctype, shape))
            col = tb.Col.from_dtype(dtype, pos=colpos)
        classdict[colname] = col
    return colpos


def nested_description(classname, pos, shape=()):
    """Return a nested column description with all PyTables data types.

    A column of a certain TYPE gets called ``c_TYPE``.  The nested
    column will be placed in the position indicated by `pos`.

    """
    classdict = {}
    append_columns(classdict, shape=shape)
    classdict["_v_pos"] = pos
    return type(classname, (tb.IsDescription,), classdict)


def table_description(classname, nclassname, shape=()):
    """Return a table description for testing queries.

    The description consists of all PyTables data types, both in the
    top level and in the ``c_nested`` nested column.  A column of a
    certain TYPE gets called ``c_TYPE``.  An extra integer column
    ``c_extra`` is also provided.  If a `shape` is given, it will be
    used for all columns.  Finally, an extra indexed column
    ``c_idxextra`` is added as well in order to provide some basic
    tests for multi-index queries.

    """
    classdict = {}
    colpos = append_columns(classdict, shape)

    ndescr = nested_description(nclassname, colpos, shape=shape)
    classdict["c_nested"] = ndescr
    colpos += 1

    extracol = tb.IntCol(shape=shape, pos=colpos)
    classdict["c_extra"] = extracol
    colpos += 1

    idxextracol = tb.IntCol(shape=shape, pos=colpos)
    classdict["c_idxextra"] = idxextracol
    colpos += 1

    return type(classname, (tb.IsDescription,), classdict)


TableDescription = table_description("TableDescription", "NestedDescription")
"""Unidimensional table description for testing queries."""

MDTableDescription = table_description(
    "MDTableDescription", "MDNestedDescription", shape=md_shape
)
"""Multidimensional table description for testing queries."""


# Table data
# ----------
table_data = {}
"""Cached table data for a given shape and number of rows."""
# Data is cached because computing it row by row is quite slow.  Hop!


def fill_table(table, shape, nrows):
    """Fill the given `table` with `nrows` rows of data.

    Values in the i-th row (where 0 <= i < `row_period`) for a
    multidimensional field with M elements span from i to i + M-1.  For
    subsequent rows, values repeat cyclically.

    The same goes for the ``c_extra`` column, but values range from
    -`row_period`/2 to +`row_period`/2.

    """
    # Reuse already computed data if possible.
    tdata = table_data.get((shape, nrows))
    if tdata is not None:
        table.append(tdata)
        table.flush()
        return

    heavy = common.heavy
    size = int(np.prod(shape, dtype=tb.utils.SizeType))

    row, value = table.row, 0
    for _nrow in range(nrows):
        data = np.arange(value, value + size).reshape(shape)
        for type_, sctype in sctype_from_type.items():
            if not heavy and type_ in heavy_types:
                continue  # skip heavy type in non-heavy mode
            colname = f"c_{type_}"
            ncolname = f"c_nested/{colname}"
            if type_ == "bool":
                coldata = data > (row_period // 2)
            elif type_ == "string":
                sdata = [
                    format(x, str_format) for x in range(value, value + size)
                ]
                coldata = np.array(sdata, dtype=sctype).reshape(shape)
            else:
                coldata = np.asarray(data, dtype=sctype)
            row[ncolname] = row[colname] = coldata
            row["c_extra"] = data - (row_period // 2)
            row["c_idxextra"] = data - (row_period // 2)
        row.append()
        value += 1
        if value == row_period:
            value = 0
    table.flush()

    # Make computed data reusable.
    tdata = table.read()
    table_data[(shape, nrows)] = tdata


class SilentlySkipTest(common.unittest.SkipTest):
    pass


# Base test cases
# ---------------
class BaseTableQueryTestCase(common.TempFileMixin, common.PyTablesTestCase):
    """Base test case for querying tables.

    Sub-classes must define the following attributes:

    ``tableDescription``
        The description of the table to be created.
    ``shape``
        The shape of data fields in the table.
    ``nrows``
        The number of data rows to be generated for the table.

    Sub-classes may redefine the following attributes:

    ``indexed``
        Whether columns shall be indexed, if possible.  Default is not
        to index them.
    ``optlevel``
        The level of optimisation of column indexes.  Default is 0.

    """

    indexed = False
    optlevel = 0

    colNotIndexable_re = re.compile(r"\bcan not be indexed\b")
    condNotBoolean_re = re.compile(r"\bdoes not have a boolean type\b")

    def create_indexes(self, colname, ncolname, extracolname):
        if not self.indexed:
            return
        try:
            kind = self.kind
            common.verbose_print(
                f"* Indexing ``{colname}`` columns. Type: {kind}."
            )
            for acolname in [colname, ncolname, extracolname]:
                acolumn = self.table.colinstances[acolname]
                acolumn.create_index(
                    kind=self.kind,
                    optlevel=self.optlevel,
                    _blocksizes=SMALL_BLOCKSIZES,
                    _testmode=True,
                )

        except TypeError as terr:
            if self.colNotIndexable_re.search(str(terr)):
                raise SilentlySkipTest(
                    "Columns of this type can not be indexed."
                )
            raise
        except NotImplementedError:
            raise SilentlySkipTest(
                "Indexing columns of this type is not supported yet."
            )

    def setUp(self):
        super().setUp()
        self.table = self.h5file.create_table(
            "/", "test", self.tableDescription, expectedrows=self.nrows
        )
        fill_table(self.table, self.shape, self.nrows)


class ScalarTableMixin:
    tableDescription = TableDescription
    shape = ()


class MDTableMixin:
    tableDescription = MDTableDescription
    shape = md_shape


# Test cases on query data
# ------------------------
operators = [
    None,
    "~",
    "<",
    "<=",
    "==",
    "!=",
    ">=",
    ">",
    ("<", "<="),
    (">", ">="),
]
"""Comparison operators to check with different types."""
heavy_operators = frozenset(["~", "<=", ">=", ">", (">", ">=")])
"""Comparison operators to be tested only in heavy mode."""
left_bound = row_period // 4
"""Operand of left side operator in comparisons with operator pairs."""
right_bound = row_period * 3 // 4
"""Operand of right side operator in comparisons with operator pairs."""
func_bound = 0.8  # must be <1 for trig functions to be able to fail
"""Operand of right side operator in comparisons with functions. """
extra_conditions = [
    "",  # uses one index
    "& ((c_extra + 1) < 0)",  # uses one index
    "| (c_idxextra > 0)",  # uses two indexes
    "| ((c_idxextra > 0) | ((c_extra + 1) > 0))",  # can't use indexes
]
"""Extra conditions to append to comparison conditions."""


class TableDataTestCase(BaseTableQueryTestCase):
    """Base test case for querying table data.

    Automatically created test method names have the format
    ``test_XNNNN``, where ``NNNN`` is the zero-padded test number and
    ``X`` indicates whether the test belongs to the light (``l``) or
    heavy (``h``) set.

    """

    _testfmt_light = "test_l{:04d}"
    _testfmt_heavy = "test_h{:04d}"


def _old_repr(o):
    if isinstance(o, np.bytes_):
        return repr(bytes(o))
    return repr(o)


def create_test_method(type_, op, extracond, func=None):
    sctype = sctype_from_type[type_]

    # Compute the value of bounds.
    condvars = {
        "bound": right_bound,
        "lbound": left_bound,
        "rbound": right_bound,
        "func_bound": func_bound,
    }
    for bname, bvalue in condvars.items():
        if type_ == "string":
            bvalue = format(int(bvalue), str_format)
        bvalue = nxtype_from_type[type_](bvalue)
        condvars[bname] = bvalue

    # Compute the name of columns.
    colname = f"c_{type_}"
    ncolname = f"c_nested/{colname}"

    # Compute the query condition.
    if not op:  # as is
        cond = colname
    elif op == "~":  # unary
        cond = f"~({colname})"
    elif op == "<" and func is None:  # binary variable-constant
        cond = f"{colname} {op} {_old_repr(condvars['bound'])}"
    elif isinstance(op, tuple):  # double binary variable-constant
        cond = f"(lbound {op[0]} {colname}) & ({colname} {op[1]} rbound)"
    elif func is not None:
        cond = f"{func}({colname}) {op} func_bound"
    else:  # function or binary variable-variable
        cond = f"{colname} {op} bound"
    if extracond:
        cond = f"({cond}) {extracond}"

    def ignore_skipped(oldmethod):
        @functools.wraps(oldmethod)
        def newmethod(self, *args, **kwargs):
            self._verboseHeader()
            try:
                return oldmethod(self, *args, **kwargs)
            except SilentlySkipTest as se:
                if se.args:
                    msg = se.args[0]
                else:
                    msg = "<skipped>"
                common.verbose_print(f"\nSkipped test: {msg}")
            finally:
                common.verbose_print("")  # separator line between tests

        return newmethod

    @ignore_skipped
    def test_method(self):
        common.verbose_print(f"* Condition is ``{cond}``.")
        # Replace bitwise operators with their logical counterparts.
        pycond = cond
        for ptop, pyop in [("&", "and"), ("|", "or"), ("~", "not")]:
            pycond = pycond.replace(ptop, pyop)
        pycond = compile(pycond, "<string>", "eval")

        table = self.table
        self.create_indexes(colname, ncolname, "c_idxextra")

        table_slice = {"start": 1, "stop": table.nrows - 5, "step": 3}
        rownos, fvalues = None, None
        # Test that both simple and nested columns work as expected.
        # Knowing how the table is filled, results must be the same.
        for acolname in [colname, ncolname]:
            # First the reference Python version.
            pyrownos, pyfvalues, pyvars = [], [], condvars.copy()
            for row in table.iterrows(**table_slice):
                pyvars[colname] = row[acolname]
                pyvars["c_extra"] = row["c_extra"]
                pyvars["c_idxextra"] = row["c_idxextra"]
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            "invalid value encountered in arc(cos|sin)",
                            RuntimeWarning,
                        )
                        isvalidrow = eval(pycond, func_info, pyvars)
                except TypeError:
                    raise SilentlySkipTest(
                        "The Python type does not support the operation."
                    )
                if isvalidrow:
                    pyrownos.append(row.nrow)
                    pyfvalues.append(row[acolname])
            pyrownos = np.array(pyrownos)  # row numbers already sorted
            pyfvalues = np.array(pyfvalues, dtype=sctype)
            pyfvalues.sort()
            common.verbose_print(
                f"* {len(pyrownos)} rows selected by Python "
                f"from ``{acolname}``."
            )
            if rownos is None:
                rownos = pyrownos  # initialise reference results
                fvalues = pyfvalues
            else:
                self.assertTrue(np.all(pyrownos == rownos))  # check
                self.assertTrue(np.all(pyfvalues == fvalues))

            # Then the in-kernel or indexed version.
            ptvars = condvars.copy()
            ptvars[colname] = table.colinstances[acolname]
            ptvars["c_extra"] = table.colinstances["c_extra"]
            ptvars["c_idxextra"] = table.colinstances["c_idxextra"]
            try:
                isidxq = table.will_query_use_indexing(cond, ptvars)
                # Query twice to trigger possible query result caching.
                ptrownos = [
                    table.get_where_list(
                        cond, condvars, sort=True, **table_slice
                    )
                    for _ in range(2)
                ]
                ptfvalues = [
                    table.read_where(
                        cond, condvars, field=acolname, **table_slice
                    )
                    for _ in range(2)
                ]
            except TypeError:
                raise SilentlySkipTest("The condition is not boolean.")
            except NotImplementedError:
                raise SilentlySkipTest(
                    "The PyTables type does not support the operation."
                )
            for ptfvals in ptfvalues:  # row numbers already sorted
                ptfvals.sort()
            common.verbose_print(
                f"* {len(ptrownos[0])} rows selected by "
                f"PyTables from ``{acolname}``",
                nonl=True,
            )
            common.verbose_print(f"(indexing: {'yes' if isidxq else 'no'}).")
            self.assertTrue(np.all(ptrownos[0] == rownos))
            self.assertTrue(np.all(ptfvalues[0] == fvalues))
            # The following test possible caching of query results.
            self.assertTrue(np.all(ptrownos[0] == ptrownos[1]))
            self.assertTrue(np.all(ptfvalues[0] == ptfvalues[1]))

    test_method.__doc__ = f"Testing ``{cond}``."
    return test_method


def add_test_method(type_, op, extracond="", func=None):
    global testn
    # Decide to which set the test belongs.
    heavy = type_ in heavy_types or op in heavy_operators
    if heavy:
        testfmt = TableDataTestCase._testfmt_heavy
    else:
        testfmt = TableDataTestCase._testfmt_light
    tmethod = create_test_method(type_, op, extracond, func)
    # The test number is appended to the docstring to help
    # identify failing methods in non-verbose mode.
    tmethod.__name__ = testfmt.format(testn)
    tmethod.__doc__ += testfmt.format(testn)
    setattr(TableDataTestCase, tmethod.__name__, tmethod)
    testn += 1


# Create individual tests.  You may restrict which tests are generated
# by replacing the sequences in the ``for`` statements.  For instance:
testn = 0
for type_ in type_info:  # for type_ in ['string']:
    for op in operators:  # for op in ['!=']:
        for extracond in extra_conditions:  # for extracond in ['']:
            add_test_method(type_, op, extracond)

for type_ in ["float32", "float64"]:
    for func in func_info:  # i for func in ['log10']:
        for op in operators:
            add_test_method(type_, op, func=func)

# Base classes for non-indexed queries.
NX_BLOCK_SIZE1 = 128  # from ``interpreter.c`` in Numexpr
NX_BLOCK_SIZE2 = 8  # from ``interpreter.c`` in Numexpr


class SmallNITableMixin:
    nrows = row_period * 2
    assert NX_BLOCK_SIZE2 < nrows < NX_BLOCK_SIZE1
    assert nrows % NX_BLOCK_SIZE2 != 0  # to have some residual rows


class BigNITableMixin:
    nrows = row_period * 3
    assert nrows > NX_BLOCK_SIZE1 + NX_BLOCK_SIZE2
    assert nrows % NX_BLOCK_SIZE1 != 0
    assert nrows % NX_BLOCK_SIZE2 != 0  # to have some residual rows


# Parameters for non-indexed queries.
table_sizes = ["Small", "Big"]
heavy_table_sizes = frozenset(["Big"])
table_ndims = ["Scalar"]  # to enable multidimensional testing, include 'MD'

# Non-indexed queries: ``[SB][SM]TDTestCase``, where:
#
# 1. S is for small and B is for big size table.
#    Sizes are listed in `table_sizes`.
# 2. S is for scalar and M for multidimensional columns.
#    Dimensionalities are listed in `table_ndims`.


def niclassdata():
    for size in table_sizes:
        heavy = size in heavy_table_sizes
        for ndim in table_ndims:
            classname = f"{size[0]}{ndim[0]}TDTestCase"
            cbasenames = (
                f"{size}NITableMixin",
                f"{ndim}TableMixin",
                "TableDataTestCase",
            )
            classdict = {"heavy": heavy}
            yield (classname, cbasenames, classdict)


# Base classes for the different type index.
class UltraLightITableMixin:
    kind = "ultralight"


class LightITableMixin:
    kind = "light"


class MediumITableMixin:
    kind = "medium"


class FullITableMixin:
    kind = "full"


# Base classes for indexed queries.


class SmallSTableMixin:
    nrows = 50


class MediumSTableMixin:
    nrows = 100


class BigSTableMixin:
    nrows = 500


# Parameters for indexed queries.
ckinds = ["UltraLight", "Light", "Medium", "Full"]
itable_sizes = ["Small", "Medium", "Big"]
heavy_itable_sizes = frozenset(["Medium", "Big"])
itable_optvalues = [0, 1, 3, 7, 9]
heavy_itable_optvalues = frozenset([0, 1, 7, 9])

# Indexed queries: ``[SMB]I[ulmf]O[01379]TDTestCase``, where:
#
# 1. S is for small, M for medium and B for big size table.
#    Sizes are listed in `itable_sizes`.
# 2. U is for 'ultraLight', L for 'light', M for 'medium', F for 'Full' indexes
#    Index types are listed in `ckinds`.
# 3. 0 to 9 is the desired index optimization level.
#    Optimizations are listed in `itable_optvalues`.


def iclassdata():
    for ckind in ckinds:
        for size in itable_sizes:
            for optlevel in itable_optvalues:
                heavy = (
                    optlevel in heavy_itable_optvalues
                    or size in heavy_itable_sizes
                )
                classname = f"{size[0]}I{ckind[0]}O{optlevel}TDTestCase"
                cbasenames = (
                    f"{size}STableMixin",
                    f"{ckind}ITableMixin",
                    "ScalarTableMixin",
                    "TableDataTestCase",
                )
                classdict = {
                    "heavy": heavy,
                    "optlevel": optlevel,
                    "indexed": True,
                }
                yield (classname, cbasenames, classdict)


# Create test classes.
for cdatafunc in [niclassdata, iclassdata]:
    for cname, cbasenames, cdict in cdatafunc():
        cbases = tuple(eval(cbase) for cbase in cbasenames)
        class_ = type(cname, cbases, cdict)
        locals()[cname] = class_


# Test cases on query usage
# -------------------------
class BaseTableUsageTestCase(BaseTableQueryTestCase):
    nrows = row_period


_gvar = None
"""Use this when a global variable is needed."""


class ScalarTableUsageTestCase(ScalarTableMixin, BaseTableUsageTestCase):
    """Test case for query usage on scalar tables.

    This also tests for most usage errors and situations.

    """

    def test_empty_condition(self):
        """Using an empty condition."""

        self.assertRaises(SyntaxError, self.table.where, "")

    def test_syntax_error(self):
        """Using a condition with a syntax error."""

        self.assertRaises(SyntaxError, self.table.where, "foo bar")

    def test_unsupported_object(self):
        """Using a condition with an unsupported object."""

        self.assertRaises((TypeError, ValueError), self.table.where, "[]")
        self.assertRaises(TypeError, self.table.where, "obj", {"obj": {}})
        self.assertRaises(
            (TypeError, ValueError), self.table.where, "c_bool < []"
        )

    def test_unsupported_syntax(self):
        """Using a condition with unsupported syntax."""

        self.assertRaises(
            (TypeError, ValueError), self.table.where, "c_bool[0]"
        )
        self.assertRaises(TypeError, self.table.where, "c_bool()")
        self.assertRaises(NameError, self.table.where, "c_bool.__init__")

    def test_no_column(self):
        """Using a condition with no participating columns."""

        self.assertRaises(ValueError, self.table.where, "True")

    def test_foreign_column(self):
        """Using a condition with a column from other table."""

        table2 = self.h5file.create_table("/", "other", self.tableDescription)
        self.assertRaises(
            ValueError,
            self.table.where,
            "c_int32_a + c_int32_b > 0",
            {
                "c_int32_a": self.table.cols.c_int32,
                "c_int32_b": table2.cols.c_int32,
            },
        )

    def test_unsupported_op(self):
        """Using a condition with unsupported operations on types."""

        NIE = NotImplementedError
        self.assertRaises(NIE, self.table.where, "c_complex128 > 0j")
        self.assertRaises(NIE, self.table.where, 'c_string + b"a" > b"abc"')

    def test_not_boolean(self):
        """Using a non-boolean condition."""

        self.assertRaises(TypeError, self.table.where, "c_int32")

    def test_nested_col(self):
        """Using a condition with nested columns."""

        self.assertRaises(TypeError, self.table.where, "c_nested")

    def test_implicit_col(self):
        """Using implicit column names in conditions."""

        # If implicit columns didn't work, a ``NameError`` would be raised.
        self.assertRaises(TypeError, self.table.where, "c_int32")
        # If overriding didn't work, no exception would be raised.
        self.assertRaises(
            TypeError,
            self.table.where,
            "c_bool",
            {"c_bool": self.table.cols.c_int32},
        )
        # External variables do not override implicit columns.

        def where_with_locals():
            c_int32 = self.table.cols.c_bool  # this wouldn't cause an error
            self.assertIsNotNone(c_int32)
            self.table.where("c_int32")

        self.assertRaises(TypeError, where_with_locals)

    def test_query_coordinates_with_local_bound(self):
        """Both query consumers resolve caller locals for stepped reads."""
        bound = 7
        expected = np.arange(bound, self.nrows, 2)
        coords = self.table.get_where_list("c_int32 >= bound", start=1, step=2)
        values = self.table.read_where(
            "c_int32 >= bound", field="c_int32", start=1, step=2
        )
        self.assertEqual(coords.dtype, tb.utils.SizeType)
        np.testing.assert_array_equal(coords, expected)
        np.testing.assert_array_equal(values, expected)

    def test_condition_vars(self):
        """Using condition variables in conditions."""

        # If condition variables didn't work, a ``NameError`` would be raised.
        self.assertRaises(
            NotImplementedError,
            self.table.where,
            "c_string > bound",
            {"bound": 0},
        )

        def where_with_locals():
            bound = "foo"  # this wouldn't cause an error
            # silence pyflakes warnings
            self.assertIsInstance(bound, str)
            self.table.where("c_string > bound", {"bound": 0})

        self.assertRaises(NotImplementedError, where_with_locals)

        def where_with_globals():
            global _gvar
            _gvar = "foo"  # this wouldn't cause an error
            # silence pyflakes warnings
            self.assertIsInstance(_gvar, str)
            try:
                self.table.where("c_string > _gvar", {"_gvar": 0})
            finally:
                del _gvar  # to keep global namespace clean

        self.assertRaises(NotImplementedError, where_with_globals)

    def test_scopes(self):
        """Looking up different scopes for variables."""

        # Make sure the variable is not implicit.
        self.assertRaises(NameError, self.table.where, "col")

        # First scope: dictionary of condition variables.
        self.assertRaises(
            TypeError,
            self.table.where,
            "col",
            {"col": self.table.cols.c_int32},
        )

        # Second scope: local variables.
        def where_whith_locals():
            col = self.table.cols.c_int32
            self.assertIsNotNone(col)
            self.table.where("col")

        self.assertRaises(TypeError, where_whith_locals)

        # Third scope: global variables.
        def where_with_globals():
            global _gvar
            _gvar = self.table.cols.c_int32
            # silence pyflakes warnings
            self.assertIsNotNone(_gvar)
            try:
                self.table.where("_gvar")
            finally:
                del _gvar  # to keep global namespace clean

        self.assertRaises(TypeError, where_with_globals)


class MDTableUsageTestCase(MDTableMixin, BaseTableUsageTestCase):
    """Test case for query usage on multidimensional tables."""

    def test(self):
        """Using a condition on a multidimensional table."""

        # Easy: queries on multidimensional tables are not implemented yet!
        self.assertRaises(NotImplementedError, self.table.where, "c_bool")


class IndexedTableUsage(ScalarTableMixin, BaseTableUsageTestCase):
    """Test case for query usage on indexed tables.

    Indexing could be used in more cases, but it is expected to kick in
    at least in the cases tested here.

    """

    nrows = 50
    indexed = True

    def setUp(self):
        super().setUp()
        self.table.cols.c_bool.create_index(_blocksizes=SMALL_BLOCKSIZES)
        self.table.cols.c_int32.create_index(_blocksizes=SMALL_BLOCKSIZES)
        self.will_query_use_indexing = self.table.will_query_use_indexing
        self.compileCondition = self.table._compile_condition
        self.requiredExprVars = self.table._required_expr_vars
        usable_idxs = set()
        for expr in self.idx_expr:
            idxvar = expr[0]
            if idxvar not in usable_idxs:
                usable_idxs.add(idxvar)
        self.usable_idxs = frozenset(usable_idxs)

    def test(self):
        for condition in self.conditions:
            c_usable_idxs = self.will_query_use_indexing(condition, {})
            self.assertEqual(
                c_usable_idxs,
                self.usable_idxs,
                f"\nQuery with condition: ``{condition}``\n"
                f"Computed usable indexes are: "
                f"``{c_usable_idxs}``\nand should be: "
                f"``{self.usable_idxs}``",
            )
            condvars = self.requiredExprVars(condition, None)
            compiled = self.compileCondition(condition, condvars)
            c_idx_expr = compiled.index_expressions
            self.assertEqual(
                c_idx_expr,
                self.idx_expr,
                f"\nWrong index expression in condition:\n"
                f"``{condition}``\nCompiled index expression is:"
                f"\n``{c_idx_expr}``\nand should be:\n"
                f"``{self.idx_expr}``",
            )
            c_str_expr = compiled.string_expression
            self.assertEqual(
                c_str_expr,
                self.str_expr,
                f"\nWrong index operations in condition:\n"
                f"``{condition}``\nComputed index operations are:"
                f"\n``{c_str_expr}``\nand should be:\n"
                f"``{self.str_expr}``",
            )
            common.verbose_print(
                f"* Query with condition ``{condition}`` will use variables "
                f"``{compiled.index_variables}`` for indexing."
            )


class IndexedTableUsage1(IndexedTableUsage):
    conditions = [
        "(c_int32 > 0)",
        "(c_int32 > 0) & (c_extra > 0)",
        "(c_int32 > 0) & ((~c_bool) | (c_extra > 0))",
        "(c_int32 > 0) & ((c_extra < 3) & (c_extra > 0))",
    ]
    idx_expr = [("c_int32", ("gt",), (0,))]
    str_expr = "e0"


class IndexedTableUsage2(IndexedTableUsage):
    conditions = [
        "(c_int32 > 0) & (c_int32 < 5)",
        "(c_int32 > 0) & (c_int32 < 5) & (c_extra > 0)",
        "(c_int32 > 0) & (c_int32 < 5) & ((c_bool == True) | (c_extra > 0))",
        "(c_int32 > 0) & (c_int32 < 5) & ((c_extra > 0) | (c_bool == True))",
    ]
    idx_expr = [("c_int32", ("gt", "lt"), (0, 5))]
    str_expr = "e0"


class IndexedTableUsage3(IndexedTableUsage):
    conditions = [
        "(c_bool == True)",
        "(c_bool == True) & (c_extra > 0)",
        "(c_extra > 0) & (c_bool == True)",
        "((c_extra > 0) & (c_extra < 4)) & (c_bool == True)",
        "(c_bool == True) & ((c_extra > 0) & (c_extra < 4))",
    ]
    idx_expr = [("c_bool", ("eq",), (True,))]
    str_expr = "e0"


class IndexedTableUsage4(IndexedTableUsage):
    conditions = [
        "((c_int32 > 0) & (c_bool == True)) & (c_extra > 0)",
        "((c_int32 > 0) & (c_bool == True)) & ((c_extra > 0) & (c_extra < 4))",
    ]
    idx_expr = [
        ("c_int32", ("gt",), (0,)),
        ("c_bool", ("eq",), (True,)),
    ]
    str_expr = "(e0 & e1)"


class IndexedTableUsage5(IndexedTableUsage):
    conditions = [
        "(c_int32 >= 1) & (c_int32 < 2) & (c_bool == True)",
        "(c_int32 >= 1) & (c_int32 < 2) & (c_bool == True) & (c_extra > 0)",
    ]
    idx_expr = [
        ("c_int32", ("ge", "lt"), (1, 2)),
        ("c_bool", ("eq",), (True,)),
    ]
    str_expr = "(e0 & e1)"


class IndexedTableUsage6(IndexedTableUsage):
    conditions = [
        "(c_int32 >= 1) & (c_int32 < 2) & (c_int32 > 0) & (c_int32 < 5)",
        (
            "(c_int32 >= 1) & (c_int32 < 2) & (c_int32 > 0) & (c_int32 < 5) "
            " & (c_extra > 0)"
        ),
    ]
    idx_expr = [
        ("c_int32", ("ge", "lt"), (1, 2)),
        ("c_int32", ("gt",), (0,)),
        ("c_int32", ("lt",), (5,)),
    ]
    str_expr = "((e0 & e1) & e2)"


class IndexedTableUsage7(IndexedTableUsage):
    conditions = [
        "(c_int32 >= 1) & (c_int32 < 2) & ((c_int32 > 0) & (c_int32 < 5))",
        "((c_int32 >= 1) & (c_int32 < 2)) & ((c_int32 > 0) & (c_int32 < 5))",
        (
            "((c_int32 >= 1) & (c_int32 < 2)) & ((c_int32 > 0) & "
            "(c_int32 < 5)) & (c_extra > 0)"
        ),
    ]
    idx_expr = [
        ("c_int32", ("ge", "lt"), (1, 2)),
        ("c_int32", ("gt", "lt"), (0, 5)),
    ]
    str_expr = "(e0 & e1)"


class IndexedTableUsage8(IndexedTableUsage):
    conditions = [
        "(c_extra > 0) & ((c_int32 > 0) & (c_int32 < 5))",
    ]
    idx_expr = [
        ("c_int32", ("gt", "lt"), (0, 5)),
    ]
    str_expr = "e0"


class IndexedTableUsage9(IndexedTableUsage):
    conditions = [
        "(c_extra > 0) & (c_int32 > 0) & (c_int32 < 5)",
        "((c_extra > 0) & (c_int32 > 0)) & (c_int32 < 5)",
        "(c_extra > 0) & (c_int32 > 0) & (c_int32 < 5) & (c_extra > 3)",
    ]
    idx_expr = [("c_int32", ("gt",), (0,)), ("c_int32", ("lt",), (5,))]
    str_expr = "(e0 & e1)"


class IndexedTableUsage10(IndexedTableUsage):
    conditions = [
        "(c_int32 < 5) & (c_extra > 0) & (c_bool == True)",
        "(c_int32 < 5) & (c_extra > 2) & c_bool",
        "(c_int32 < 5) & (c_bool == True) & (c_extra > 0) & (c_extra < 4)",
        "(c_int32 < 5) & (c_extra > 0) & (c_bool == True) & (c_extra < 4)",
    ]
    idx_expr = [("c_int32", ("lt",), (5,)), ("c_bool", ("eq",), (True,))]
    str_expr = "(e0 & e1)"


class IndexedTableUsage11(IndexedTableUsage):
    """Complex operations are not eligible for indexing."""

    conditions = [
        "sin(c_int32) > 0",
        "(c_int32 * 2.4) > 0",
        "(c_int32 + c_int32) > 0",
        "c_int32**2 > 0",
    ]
    idx_expr = []
    str_expr = ""


class IndexedTableUsage12(IndexedTableUsage):
    conditions = [
        "~c_bool",
        "~(c_bool)",
        "~c_bool & (c_extra > 0)",
        "~(c_bool) & (c_extra > 0)",
    ]
    idx_expr = [("c_bool", ("eq",), (False,))]
    str_expr = "e0"


class IndexedTableUsage13(IndexedTableUsage):
    conditions = [
        "~(c_bool == True)",
        "~((c_bool == True))",
        "~(c_bool == True) & (c_extra > 0)",
        "~((c_bool == True)) & (c_extra > 0)",
    ]
    idx_expr = [("c_bool", ("eq",), (False,))]
    str_expr = "e0"


class IndexedTableUsage14(IndexedTableUsage):
    conditions = [
        "~(c_int32 > 0)",
        "~((c_int32 > 0)) & (c_extra > 0)",
        "~(c_int32 > 0) & ((~c_bool) | (c_extra > 0))",
        "~(c_int32 > 0) & ((c_extra < 3) & (c_extra > 0))",
    ]
    idx_expr = [("c_int32", ("le",), (0,))]
    str_expr = "e0"


class IndexedTableUsage15(IndexedTableUsage):
    conditions = [
        "(~(c_int32 > 0) | ~c_bool)",
        "(~(c_int32 > 0) | ~(c_bool)) & (c_extra > 0)",
        "(~(c_int32 > 0) | ~(c_bool == True)) & ((c_extra > 0)&(c_extra < 4))",
    ]
    idx_expr = [
        ("c_int32", ("le",), (0,)),
        ("c_bool", ("eq",), (False,)),
    ]
    str_expr = "(e0 | e1)"


class IndexedTableUsage16(IndexedTableUsage):
    conditions = [
        "(~(c_int32 > 0) & ~(c_int32 < 2))",
        "(~(c_int32 > 0) & ~(c_int32 < 2)) & (c_extra > 0)",
        "(~(c_int32 > 0) & ~(c_int32 < 2)) & ((c_extra > 0) & (c_extra < 4))",
    ]
    idx_expr = [
        ("c_int32", ("le",), (0,)),
        ("c_int32", ("ge",), (2,)),
    ]
    str_expr = "(e0 & e1)"


class IndexedTableUsage17(IndexedTableUsage):
    conditions = [
        "(~(c_int32 > 0) & ~(c_int32 < 2))",
        "(~(c_int32 > 0) & ~(c_int32 < 2)) & (c_extra > 0)",
        "(~(c_int32 > 0) & ~(c_int32 < 2)) & ((c_extra > 0) & (c_extra < 4))",
    ]
    idx_expr = [
        ("c_int32", ("le",), (0,)),
        ("c_int32", ("ge",), (2,)),
    ]
    str_expr = "(e0 & e1)"


# Negations of complex conditions are not supported yet


class IndexedTableUsage18(IndexedTableUsage):
    conditions = [
        "~((c_int32 > 0) & (c_bool))",
        "~((c_int32 > 0) & (c_bool)) & (c_extra > 0)",
        "~((c_int32 > 0) & (c_bool)) & ((c_extra > 0)" + " & (c_extra < 4))",
    ]
    idx_expr = []
    str_expr = ""


class IndexedTableUsage19(IndexedTableUsage):
    conditions = [
        "~((c_int32 > 0) & (c_bool)) & ((c_bool == False) & (c_extra < 4))",
    ]
    idx_expr = [
        ("c_bool", ("eq",), (False,)),
    ]
    str_expr = "e0"


class IndexedTableUsage20(IndexedTableUsage):
    conditions = [
        "((c_int32 > 0) & ~(c_bool))",
        "((c_int32 > 0) & ~(c_bool)) & (c_extra > 0)",
        (
            "((c_int32 > 0) & ~(c_bool == True)) & ((c_extra > 0) & "
            "(c_extra < 4))"
        ),
    ]
    idx_expr = [
        ("c_int32", ("gt",), (0,)),
        ("c_bool", ("eq",), (False,)),
    ]
    str_expr = "(e0 & e1)"


class IndexedTableUsage21(IndexedTableUsage):
    conditions = [
        "(~(c_int32 > 0) & (c_bool))",
        "(~(c_int32 > 0) & (c_bool)) & (c_extra > 0)",
        (
            "(~(c_int32 > 0) & (c_bool == True)) & ((c_extra > 0) & "
            "(c_extra < 4))"
        ),
    ]
    idx_expr = [
        ("c_int32", ("le",), (0,)),
        ("c_bool", ("eq",), (True,)),
    ]
    str_expr = "(e0 & e1)"


class IndexedTableUsage22(IndexedTableUsage):
    conditions = [
        "~((c_int32 >= 1) & (c_int32 < 2)) & ~(c_bool == True)",
        "~(c_bool == True) & (c_extra > 0)",
        (
            "~((c_int32 >= 1) & (c_int32 < 2)) & (~(c_bool == True) & "
            "(c_extra > 0))"
        ),
    ]
    idx_expr = [
        ("c_bool", ("eq",), (False,)),
    ]
    str_expr = "e0"


class IndexedTableUsage23(IndexedTableUsage):
    conditions = [
        "c_int32 != 1",
        "c_bool != False",
        "~(c_int32 != 1)",
        "~(c_bool != False)",
        "(c_int32 != 1) & (c_extra != 2)",
    ]
    idx_expr = []
    str_expr = ""


class IndexedTableUsage24(IndexedTableUsage):
    conditions = [
        "c_bool",
        "c_bool == True",
        "True == c_bool",
        "~(~c_bool)",
        "~~c_bool",
        "~~~~c_bool",
        "~(~c_bool) & (c_extra != 2)",
    ]
    idx_expr = [
        ("c_bool", ("eq",), (True,)),
    ]
    str_expr = "e0"


class IndexedTableUsage25(IndexedTableUsage):
    conditions = [
        "~c_bool",
        "c_bool == False",
        "False == c_bool",
        "~(c_bool)",
        "~((c_bool))",
        "~~~c_bool",
        "~~(~c_bool) & (c_extra != 2)",
    ]
    idx_expr = [
        ("c_bool", ("eq",), (False,)),
    ]
    str_expr = "e0"


class IndexedTableUsage26(IndexedTableUsage):
    conditions = [
        "c_bool != True",
        "True != c_bool",
        "c_bool != False",
        "False != c_bool",
    ]
    idx_expr = []
    str_expr = ""


class IndexedTableUsage27(IndexedTableUsage):
    conditions = [
        "(c_int32 == 3) | c_bool | (c_int32 == 5)",
        "(((c_int32 == 3) | (c_bool == True)) | (c_int32 == 5))&(c_extra > 0)",
    ]
    idx_expr = [
        ("c_int32", ("eq",), (3,)),
        ("c_bool", ("eq",), (True,)),
        ("c_int32", ("eq",), (5,)),
    ]
    str_expr = "((e0 | e1) | e2)"


class IndexedTableUsage28(IndexedTableUsage):
    conditions = [
        "((c_int32 == 3) | c_bool) & (c_int32 == 5)",
        "(((c_int32 == 3) | (c_bool == True)) & (c_int32 == 5))&(c_extra > 0)",
    ]
    idx_expr = [
        ("c_int32", ("eq",), (3,)),
        ("c_bool", ("eq",), (True,)),
        ("c_int32", ("eq",), (5,)),
    ]
    str_expr = "((e0 | e1) & e2)"


class IndexedTableUsage29(IndexedTableUsage):
    conditions = [
        "(c_int32 == 3) | ((c_int32 == 4) & (c_int32 == 5))",
        "((c_int32 == 3) | ((c_int32 == 4) & (c_int32 == 5))) & (c_extra > 0)",
    ]
    idx_expr = [
        ("c_int32", ("eq",), (3,)),
        ("c_int32", ("eq",), (4,)),
        ("c_int32", ("eq",), (5,)),
    ]
    str_expr = "(e0 | (e1 & e2))"


class IndexedTableUsage30(IndexedTableUsage):
    conditions = [
        "((c_int32 == 3) | (c_int32 == 4)) & (c_int32 == 5)",
        "((c_int32 == 3) | (c_int32 == 4)) & (c_int32 == 5) & (c_extra > 0)",
    ]
    idx_expr = [
        ("c_int32", ("eq",), (3,)),
        ("c_int32", ("eq",), (4,)),
        ("c_int32", ("eq",), (5,)),
    ]
    str_expr = "((e0 | e1) & e2)"


class IndexedTableUsage31(IndexedTableUsage):
    conditions = [
        "(c_extra > 0) & ((c_extra < 4) & (c_bool == True))",
        "(c_extra > 0) & ((c_bool == True) & (c_extra < 5))",
        "((c_int32 > 0) | (c_extra > 0)) & (c_bool == True)",
    ]
    idx_expr = [
        ("c_bool", ("eq",), (True,)),
    ]
    str_expr = "e0"


class IndexedTableUsage32(IndexedTableUsage):
    conditions = [
        "(c_int32 < 5) & (c_extra > 0) & (c_bool == True) | (c_extra < 4)",
    ]
    idx_expr = []
    str_expr = ""


class IndexedTableUsage33(IndexedTableUsage):
    """Comparisons of an indexed column with another column."""

    conditions = [
        "c_int32 > c_extra",
        "c_extra <= c_int32",
        "c_int32 == c_int32",
        "(c_int32 > 0) & (c_int32 < c_extra)",
    ]
    idx_expr = []
    str_expr = ""

    def test_results(self):
        """The rows are the same as without using the index."""

        data = self.table.read()
        expected = {
            "c_int32 > c_extra": data["c_int32"] > data["c_extra"],
            "c_extra <= c_int32": data["c_extra"] <= data["c_int32"],
            "c_int32 == c_int32": data["c_int32"] == data["c_int32"],
            "(c_int32 > 0) & (c_int32 < c_extra)": (data["c_int32"] > 0)
            & (data["c_int32"] < data["c_extra"]),
        }
        for condition in self.conditions:
            self.assertEqual(
                self.table.get_where_list(condition).tolist(),
                np.flatnonzero(expected[condition]).tolist(),
                f"Wrong rows for condition ``{condition}``",
            )


class IndexedLimitsOutsideRangeTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    """Limits outside the range of an indexed integer column are valid."""

    def test_limits(self):
        for name in ("i1", "u1", "i2", "u2", "i4", "u4", "i8"):
            info = np.iinfo(name)
            data = np.repeat(np.array([info.min, 5, info.max], name), 100)
            table = self.h5file.create_table(
                "/", name, np.rec.fromarrays([data], names="x")
            )
            # Two full slices of 128 rows and a last row
            table.cols.x.create_index(_blocksizes=(512, 256, 128, 32))
            self.assertEqual(table.cols.x.index.nslices, 2)
            below, above = [-np.inf, -1e19], [np.inf, 1e19]
            if name != "i8":
                below.append(int(info.min) - 1)
                above.append(int(info.max) + 1)

            expected = {"x < v": 0, "x <= v": 0, "x > v": 300, "x >= v": 300}
            expected |= {"x == v": 0, "(x > v) & (x < 9)": 200}
            for condition, nrows in expected.items():
                for v in below:
                    with self.subTest(name=name, condition=condition, v=v):
                        coords = table.get_where_list(condition, {"v": v})
                        self.assertEqual(len(coords), nrows)

            expected = {"x < v": 300, "x <= v": 300, "x > v": 0, "x >= v": 0}
            expected |= {"x == v": 0, "(x > 2) & (x < v)": 200}
            for condition, nrows in expected.items():
                for v in above:
                    with self.subTest(name=name, condition=condition, v=v):
                        coords = table.get_where_list(condition, {"v": v})
                        self.assertEqual(len(coords), nrows)


class IndexedTableUsage34(IndexedTableUsage):
    """Other indexed columns are still used next to such comparisons."""

    conditions = [
        "(c_bool == True) & (c_int32 > c_extra)",
        "(c_int32 > c_extra) & (c_bool == True)",
    ]
    idx_expr = [
        ("c_bool", ("eq",), (True,)),
    ]
    str_expr = "e0"


class NestedIndexConditionsTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    """Nested index conditions preserve the query's boolean grouping."""

    def setUp(self):
        super().setUp()
        rows = np.empty(
            2000,
            dtype=[
                ("open", "f8"),
                ("symbol", "S5"),
                ("extra", "i4"),
                ("flag", "?"),
            ],
        )
        rows["open"] = np.arange(len(rows)) // 10
        rows["symbol"] = np.tile(
            [b"sym_0", b"sym_1", b"sym_2", b"sym_3", b"sym_4"], 400
        )
        rows["extra"] = np.arange(len(rows)) % 3
        rows["flag"] = np.arange(len(rows)) % 2 == 0
        self.table = self.h5file.create_table("/", "test", rows, chunkshape=32)
        for name in ("open", "symbol", "flag"):
            self.table.cols._f_col(name).create_csindex()

    def check_queries(self, queries):
        data = self.table.read()
        columns = {name: data[name] for name in data.dtype.names}
        for condition, indexes in queries:
            with self.subTest(condition=condition):
                expected = np.flatnonzero(
                    eval(condition, {}, columns)
                ).tolist()
                self.assertEqual(
                    self.table.will_query_use_indexing(condition),
                    frozenset(indexes),
                )
                self.assertEqual(
                    self.table.get_where_list(condition).tolist(), expected
                )
                self.assertEqual(
                    [row.nrow for row in self.table.where(condition)], expected
                )

    def test_disjunction(self):
        first = "(open == 50) & (symbol == b'sym_0')"
        second = "(open == 100) & (symbol == b'sym_0')"
        self.assertEqual(self.table.get_where_list(first).tolist(), [500, 505])
        self.assertEqual(
            self.table.get_where_list(second).tolist(), [1000, 1005]
        )
        self.assertEqual(
            self.table.get_where_list(f"({first}) | ({second})").tolist(),
            [500, 505, 1000, 1005],
        )

    def test_grouping(self):
        queries = [
            (
                "((open == 50) & (symbol == b'sym_0')) | "
                "((open == 100) & (symbol == b'sym_1'))"
            ),
            (
                "((open == 50) | (open == 100)) & "
                "((symbol == b'sym_0') | (symbol == b'sym_1'))"
            ),
            "(open == 50) & ((symbol == b'sym_0') | (symbol == b'sym_1'))",
            "((symbol == b'sym_0') | (symbol == b'sym_1')) & (open == 50)",
            "(open == 50) | ((open == 100) & (symbol == b'sym_0'))",
            "((open == 100) & (symbol == b'sym_0')) | (open == 50)",
            (
                "(((open > 40) & (open < 60)) & (symbol == b'sym_0')) | "
                "(((open > 90) & (open < 110)) & (symbol == b'sym_1'))"
            ),
        ]
        self.check_queries(
            [(condition, ("open", "symbol")) for condition in queries]
        )
        self.check_queries(
            [
                (
                    "((open == 50) & flag) | ((open == 100) & ~flag)",
                    ("open", "flag"),
                ),
            ]
        )

    def test_partial_indexing(self):
        self.check_queries(
            [
                (
                    (
                        "((open == 50) & (extra == 0)) | ((open == 100) & "
                        "(extra == 1))"
                    ),
                    ("open",),
                ),
                (
                    (
                        "(((open == 50) & (symbol == b'sym_0')) | "
                        "(extra == 1)) & flag"
                    ),
                    ("flag",),
                ),
                (
                    (
                        "flag & ((extra == 1) | "
                        "((open == 50) & (symbol == b'sym_0')))"
                    ),
                    ("flag",),
                ),
                ("((open == 50) & (symbol == b'sym_0')) | (extra == 1)", ()),
                ("(extra == 1) | ((open == 50) & (symbol == b'sym_0'))", ()),
                ("~((open == 50) & (symbol == b'sym_0')) & flag", ("flag",)),
            ]
        )

    def test_reopened(self):
        self._reopen()
        self.table = self.h5file.root.test
        self.test_grouping()
        self.test_partial_indexing()


class FunctionNamedColumnsTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    """Querying columns named like a Numexpr function (e.g. ``where``)."""

    def setUp(self):
        super().setUp()
        rows = np.array(
            [(b"A", b"B", 1.0), (b"C", b"D", -2.0), (b"A", b"D", 3.0)],
            dtype=[("where", "S1"), ("where_", "S1"), ("abs", "f8")],
        )
        self.table = self.h5file.create_table("/", "test", rows)

    def query(self, condition):
        return [row.nrow for row in self.table.where(condition)]

    def test_column(self):
        self.assertEqual(self.query("where == b'A'"), [0, 2])
        self.assertEqual(self.query("abs > 0"), [0, 2])

    def test_function_of_column(self):
        self.assertEqual(self.query("abs(abs) > 1.5"), [1, 2])
        self.assertEqual(self.query("where(abs > 0, abs, 0) > 2"), [2])

    def test_indexed_column(self):
        self.table.cols.abs.create_index()
        condition = "(abs > 0) & (where_ == b'D')"
        self.assertEqual(
            self.table.will_query_use_indexing(condition), frozenset(["abs"])
        )
        self.assertEqual(self.query(condition), [2])


class NegatedIndexedConditionTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    """Negated comparisons give the same rows with and without an index."""

    def test_negated_comparisons(self):
        nrows = 1000
        data = np.zeros(nrows, dtype=[("i", "i4"), ("x", "f8"), ("s", "S1")])
        data["i"] = data["x"] = np.arange(nrows) // 100
        data["x"][900:] = np.nan
        data["s"] = np.where(data["i"] < 5, b"a", b"b")
        table = self.h5file.create_table("/", "t", data, chunkshape=(10,))
        i, x, s = data["i"], data["x"], data["s"]
        expected = {
            "~(i == 0)": ~(i == 0),
            "~(i == 1)": ~(i == 1),
            "~(i == 2)": ~(i == 2),
            "~(i == v)": ~(i == 1),
            "~(s == b'a')": ~(s == b"a"),
            "~(x == 0.0)": ~(x == 0.0),
            "~(x < 2)": ~(x < 2),
        }
        for name in data.dtype.names:
            table.cols._f_col(name).create_index()

        for condition, mask in expected.items():
            with self.subTest(condition=condition):
                np.testing.assert_array_equal(
                    table.get_where_list(condition, {"v": 1}),
                    np.flatnonzero(mask),
                )


class ReusedVariableTestCase(common.TempFileMixin, common.PyTablesTestCase):
    """The same condition can be reused with other columns or values."""

    def setUp(self):
        super().setUp()
        nrows = 100
        data = np.zeros(
            nrows,
            dtype=[
                ("a", "i4"),
                ("b", "i4"),
                ("info", [("x", "f8"), ("y", "f8")]),
            ],
        )
        data["a"] = data["info"]["x"] = np.arange(nrows)
        data["b"] = data["info"]["y"] = np.arange(nrows)[::-1]
        self.table = self.h5file.create_table("/", "test", data)
        for name in self.table.colpathnames:
            self.table.cols._f_col(name).create_csindex()

    def check(self, condition, condvars, expected):
        self.assertTrue(
            self.table.will_query_use_indexing(condition, condvars)
        )
        self.assertEqual(
            self.table.get_where_list(condition, condvars).tolist(), expected
        )

    def test_columns(self):
        first, last = [0, 1, 2], [97, 98, 99]
        for name, expected in (
            ("a", first),
            ("b", last),
            ("info/x", first),
            ("info/y", last),
            ("a", first),
        ):
            with self.subTest(column=name):
                col = self.table.cols._f_col(name)
                self.check("col < 3", {"col": col}, expected)

    def test_columns_empty_result(self):
        cols = self.table.cols
        cols.a[:] = np.arange(100) + 1000
        self.table.flush()
        self.table.reindex_dirty()
        self.check("col < 3", {"col": cols.a}, [])
        self.check("col < 3", {"col": cols.b}, [97, 98, 99])

    def test_swapped_columns(self):
        a, b = self.table.cols.a, self.table.cols.b
        condition = "(x < 3) & (y > 10)"
        self.check(condition, {"x": a, "y": b}, [0, 1, 2])
        self.check(condition, {"x": b, "y": a}, [97, 98, 99])

    def test_value_types(self):
        # Adding one to this value has no effect in single precision
        condition = "(a < 3) & (val + one > val)"
        one = np.float32(1)
        self.check(condition, {"val": np.float32(2**24), "one": one}, [])
        self.check(
            condition, {"val": np.float64(2**24), "one": one}, [0, 1, 2]
        )


class MixedReductionsTestCase(common.TempFileMixin, common.PyTablesTestCase):
    """Combine conditions on indexes with and without reduction."""

    nrows = 3000

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(0)
        data = np.zeros(self.nrows, dtype=[("a", "i4"), ("b", "i4")])
        data["a"] = rng.permutation(self.nrows)
        data["b"] = 2 * rng.permutation(self.nrows)
        self.values = data["a"]
        self.table = self.h5file.create_table("/", "t", data, chunkshape=16)
        self.table.cols.a.create_index(kind="light", optlevel=0)
        self.table.cols.b.create_index(kind="full")
        self.assertGreater(self.table.cols.a.index.reduction, 1)
        self.assertEqual(self.table.cols.b.index.reduction, 1)

    def test_or(self):
        # No row has an odd value in b
        for condition in ("(a == v) | (b == 3)", "(b == 3) | (a == v)"):
            with self.subTest(condition=condition):
                self.assertTrue(
                    self.table.will_query_use_indexing(condition, {"v": 0})
                )
                rows = [
                    self.table.get_where_list(condition, {"v": value}).tolist()
                    for value in self.values[:100]
                ]
                self.assertEqual(rows, [[row] for row in range(100)])


class UnflushedRowsIndexedTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    """Query indexed columns if the last rows are not in the index yet."""

    chunkshape = 100
    nappended = 250

    def _create_table(self, nrows):
        data = np.zeros(nrows, dtype=[("a", "i4"), ("b", "i4")])
        data["a"] = np.arange(nrows)
        data["b"] = 2 * data["a"]
        table = self.h5file.create_table(
            "/", "t", data, chunkshape=self.chunkshape
        )
        table.cols.a.create_index(kind="light", optlevel=0)
        table.cols.b.create_index(kind="full")
        self.assertGreater(table.cols.a.index.reduction, 1)
        self.assertEqual(table.cols.b.index.reduction, 1)
        return table

    def _append(self, table):
        data = np.zeros(self.nappended, dtype=table.dtype)
        data["a"] = 50005
        data["b"] = 60005
        table.append(data)
        for index in (table.cols.a.index, table.cols.b.index):
            self.assertFalse(index.dirty)
            self.assertLess(index.nelements, table.nrows)

    def test_conditions(self):
        # The index ends at the end of a chunk or within a chunk
        for nrows in (1800, 1810):
            new = list(range(nrows, nrows + self.nappended))
            for condition, expected in (
                ("a == 50005", new),
                ("b == 60005", new),
                ("(b == 60005) | (b == 4)", [2, *new]),
                ("(b == 60005) & (a == 50005)", new),
                ("(a == 50005) | (b == 3)", new),
                ("(b == 3) | (a == 50005)", new),
                ("(a == 99999) | (b == 3)", []),
                ("(b == 3) | (a == 99999)", []),
            ):
                table = self._create_table(nrows)
                self._append(table)
                with self.subTest(nrows=nrows, condition=condition):
                    self.assertTrue(table.will_query_use_indexing(condition))
                    rows = table.get_where_list(condition).tolist()
                    self.assertEqual(rows, expected)
                table.remove()

    def test_range(self):
        table = self._create_table(1810)
        self._append(table)
        for start, stop, step in ((5, 2051, 2), (1815, 1999, 3), (0, 1810, 1)):
            with self.subTest(start=start, stop=stop, step=step):
                rows = table.get_where_list(
                    "b == 60005", start=start, stop=stop, step=step
                )
                expected = [
                    row for row in range(start, stop, step) if row >= 1810
                ]
                self.assertEqual(rows.tolist(), expected)

    def test_repeated_query(self):
        table = self._create_table(1810)
        self.assertEqual(table.get_where_list("b == 60005").tolist(), [])
        for i in range(1, 3):
            self._append(table)
            expected = list(range(1810, 1810 + i * self.nappended))
            for _ in range(2):  # the second time from the cache
                rows = table.get_where_list("b == 60005")
                self.assertEqual(rows.tolist(), expected)
        table.flush()
        rows = table.get_where_list("b == 60005")
        self.assertEqual(rows.tolist(), expected)


# Main part
# ---------
def suite():
    """Return a test suite consisting of all the test cases in the module."""

    test_suite = common.unittest.TestSuite()

    cdatafuncs = [niclassdata]  # non-indexing data tests
    cdatafuncs.append(iclassdata)  # indexing data tests

    heavy = common.heavy
    # Choose which tests to run in classes with autogenerated tests.
    if heavy:
        autoprefix = "test"  # all tests
    else:
        autoprefix = "test_l"  # only light tests

    # Tests on query data.
    for cdatafunc in cdatafuncs:
        for cdata in cdatafunc():
            class_ = eval(cdata[0])
            if heavy or not class_.heavy:
                suite_ = common.make_suite(class_, prefix=autoprefix)
                test_suite.addTest(suite_)
    # Tests on query usage.
    test_suite.addTest(common.make_suite(ScalarTableUsageTestCase))
    test_suite.addTest(common.make_suite(MDTableUsageTestCase))
    test_suite.addTest(common.make_suite(IndexedTableUsage1))
    test_suite.addTest(common.make_suite(IndexedTableUsage2))
    test_suite.addTest(common.make_suite(IndexedTableUsage3))
    test_suite.addTest(common.make_suite(IndexedTableUsage4))
    test_suite.addTest(common.make_suite(IndexedTableUsage5))
    test_suite.addTest(common.make_suite(IndexedTableUsage6))
    test_suite.addTest(common.make_suite(IndexedTableUsage7))
    test_suite.addTest(common.make_suite(IndexedTableUsage8))
    test_suite.addTest(common.make_suite(IndexedTableUsage9))
    test_suite.addTest(common.make_suite(IndexedTableUsage10))
    test_suite.addTest(common.make_suite(IndexedTableUsage11))
    test_suite.addTest(common.make_suite(IndexedTableUsage12))
    test_suite.addTest(common.make_suite(IndexedTableUsage13))
    test_suite.addTest(common.make_suite(IndexedTableUsage14))
    test_suite.addTest(common.make_suite(IndexedTableUsage15))
    test_suite.addTest(common.make_suite(IndexedTableUsage16))
    test_suite.addTest(common.make_suite(IndexedTableUsage17))
    test_suite.addTest(common.make_suite(IndexedTableUsage18))
    test_suite.addTest(common.make_suite(IndexedTableUsage19))
    test_suite.addTest(common.make_suite(IndexedTableUsage20))
    test_suite.addTest(common.make_suite(IndexedTableUsage21))
    test_suite.addTest(common.make_suite(IndexedTableUsage22))
    test_suite.addTest(common.make_suite(IndexedTableUsage23))
    test_suite.addTest(common.make_suite(IndexedTableUsage24))
    test_suite.addTest(common.make_suite(IndexedTableUsage25))
    test_suite.addTest(common.make_suite(IndexedTableUsage26))
    test_suite.addTest(common.make_suite(IndexedTableUsage27))
    test_suite.addTest(common.make_suite(IndexedTableUsage28))
    test_suite.addTest(common.make_suite(IndexedTableUsage29))
    test_suite.addTest(common.make_suite(IndexedTableUsage30))
    test_suite.addTest(common.make_suite(IndexedTableUsage31))
    test_suite.addTest(common.make_suite(IndexedTableUsage32))
    test_suite.addTest(common.make_suite(IndexedTableUsage33))
    test_suite.addTest(common.make_suite(IndexedLimitsOutsideRangeTestCase))
    test_suite.addTest(common.make_suite(IndexedTableUsage34))
    test_suite.addTest(common.make_suite(NestedIndexConditionsTestCase))
    test_suite.addTest(common.make_suite(FunctionNamedColumnsTestCase))
    test_suite.addTest(common.make_suite(NegatedIndexedConditionTestCase))
    test_suite.addTest(common.make_suite(ReusedVariableTestCase))
    test_suite.addTest(common.make_suite(MixedReductionsTestCase))
    test_suite.addTest(common.make_suite(UnflushedRowsIndexedTestCase))

    return test_suite


if __name__ == "__main__":
    print_versions()
    common.parse_argv(sys.argv)
    common.unittest.main(defaultTest="suite")
