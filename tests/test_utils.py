import sys
import copy
import ntpath
import warnings
import posixpath
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import tables as tb
from tests import common
from tables.utils import print_versions
from tables.scripts import ptdump, pttree, ptrepack


class PTRepackTestCase(common.PyTablesTestCase):
    """Test ptrepack"""

    @patch("os.path.splitdrive", posixpath.splitdrive)
    @patch.object(ptrepack, "copy_leaf")
    @patch.object(ptrepack.tb, "open_file")
    def test_single_letter_filenames(self, mock_open_file, mock_copy_leaf):
        with patch.object(sys, "argv", ["ptrepack", "x:/data", "y:/out"]):
            ptrepack.main()

        self.assertEqual(mock_open_file.call_args.args, ("x", "r"))
        self.assertEqual(
            mock_copy_leaf.call_args.args, ("x", "y", "/data", "/out")
        )

    @patch("os.path.splitdrive", ntpath.splitdrive)
    @patch.object(ptrepack, "copy_leaf")
    @patch.object(ptrepack.tb, "open_file")
    def test_windows_paths_without_node(self, mock_open_file, mock_copy_leaf):
        src = r"D:\data\input.h5"
        dst = "E:/data/output.h5"
        with patch.object(sys, "argv", ["ptrepack", src, dst]):
            ptrepack.main()

        self.assertEqual(mock_open_file.call_args.args, (src, "r"))
        self.assertEqual(mock_copy_leaf.call_args.args, (src, dst, "/", "/"))

    @patch.object(ptrepack, "copy_leaf")
    @patch.object(ptrepack.tb, "open_file")
    def test_paths_windows(self, mock_open_file, mock_copy_leaf):
        """Checking handling of windows filenames: test gh-616"""

        # this filename has a semi-colon to check for
        # regression of gh-616
        src_fn = "D:\\window~1\\path\\000\\infile"
        src_path = "/"
        dst_fn = "another\\path\\"
        dst_path = "/path/in/outfile"

        argv = ["ptrepack", src_fn + ":" + src_path, dst_fn + ":" + dst_path]
        with patch.object(sys, "argv", argv):
            ptrepack.main()

        args, _ = mock_open_file.call_args_list[0]
        self.assertEqual(args, (src_fn, "r"))

        args, _ = mock_copy_leaf.call_args_list[0]
        self.assertEqual(args, (src_fn, dst_fn, src_path, dst_path))

    @patch.object(ptrepack, "copy_leaf")
    @patch.object(ptrepack.tb, "open_file")
    def test_allow_pickle(self, mock_open_file, mock_copy_leaf):
        """Checking the trusted-file command-line opt-in."""

        for extra, expected in (([], False), (["--allow-pickle"], True)):
            mock_open_file.reset_mock()
            mock_copy_leaf.reset_mock()
            argv = ["ptrepack", *extra, "trusted.h5", "out.h5"]
            with patch.object(sys, "argv", argv):
                ptrepack.main()

            _, kwargs = mock_open_file.call_args
            self.assertIs(kwargs["allow_pickle"], expected)
            _, kwargs = mock_copy_leaf.call_args
            self.assertIs(kwargs["allow_pickle"], expected)


class PTRepackNonRecursiveTestCase(
    common.TempFileMixin, common.PyTablesTestCase
):
    """Test ptrepack --non-recursive"""

    def test_table_in_subgroup(self):
        desc = {"a": tb.Int32Col()}
        self.h5file.create_table("/", "top", desc)
        self.h5file.create_table("/group", "nested", desc, createparents=True)
        self.h5file.close()

        dstfile = self.h5fname + ".out"
        self.addCleanup(Path(dstfile).unlink, missing_ok=True)
        argv = [
            "ptrepack",
            "--non-recursive",
            self.h5fname + ":/",
            dstfile + ":/",
        ]
        with patch.object(sys, "argv", argv):
            ptrepack.main()

        with tb.open_file(dstfile) as h5file:
            self.assertEqual(
                [node._v_pathname for node in h5file.walk_nodes("/")],
                ["/", "/group", "/top"],
            )


class PTDumpTestCase(common.PyTablesTestCase):
    """Test ptdump"""

    def setUp(self):
        super().setUp()
        ptdump.options.allow_pickle = False

    @patch.object(ptdump.tb, "open_file")
    @patch("sys.stdout", new_callable=StringIO)
    def test_paths_windows(self, _, mock_open_file):
        """Checking handling of windows filenames: test gh-616"""

        # this filename has a semi-colon to check for
        # regression of gh-616 (in ptdump)
        src_fn = "D:\\window~1\\path\\000\\ptdump"
        src_path = "/"

        argv = ["ptdump", src_fn + ":" + src_path]
        with patch.object(sys, "argv", argv):
            ptdump.main()

        args, kwargs = mock_open_file.call_args_list[0]
        self.assertEqual(args, (src_fn, "r"))
        self.assertEqual(kwargs, {"allow_pickle": False})

    @patch.object(ptdump.tb, "open_file")
    @patch("sys.stdout", new_callable=StringIO)
    def test_allow_pickle(self, _, mock_open_file):
        """Checking the trusted-file command-line opt-in."""

        src_fn = "trusted.h5"
        argv = ["ptdump", "--allow-pickle", src_fn]
        with patch.object(sys, "argv", argv):
            ptdump.main()

        mock_open_file.assert_called_once_with(src_fn, "r", allow_pickle=True)


class PTDumpRangeTestCase(common.TempFileMixin, common.PyTablesTestCase):
    """Test the --range option of ptdump"""

    def setUp(self):
        super().setUp()
        self.h5file.create_array("/", "array", [10, 11, 12, 13, 14])
        self.h5file.close()

    def test_range_follows_slice_semantics(self):
        cases = {
            "-2,None": [3, 4],
            "0,-2": [0, 1, 2],
            "3,20": [3, 4],
            "None,None,-2": [4, 2, 0],
            "1,4": [1, 2, 3],
        }
        for rng, expected in cases.items():
            argv = ["ptdump", f"--range={rng}", self.h5fname + ":/array"]
            with (
                patch.object(sys, "argv", argv),
                patch.object(ptdump, "options", copy.copy(ptdump.options)),
                patch("sys.stdout", new_callable=StringIO) as stdout,
            ):
                ptdump.main()

            rows = [
                line
                for line in stdout.getvalue().splitlines()
                if line.startswith("[")
            ]
            self.assertEqual(rows, [f"[{i}] {10 + i}" for i in expected], rng)


class PTDumpInvalidStringsTestCase(common.PyTablesTestCase):
    """Test ptdump with strings that can not be decoded"""

    def test_dump(self):
        argv = ["ptdump", "-d", str(common.test_filename("vlstrings.h5"))]
        with (
            patch.object(sys, "argv", argv),
            patch.object(ptdump, "options", copy.copy(ptdump.options)),
            patch("sys.stdout", new_callable=StringIO) as stdout,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            self.assertEqual(ptdump.main(), 0)

        messages = "\n".join(str(warning.message) for warning in caught)
        for name in ("invalid_ascii", "invalid_utf8"):
            self.assertIn(f"problems reading leaf ``/{name}``", messages)
        # The next node is dumped too.
        _, _, rest = stdout.getvalue().partition("\n/nulls ")
        self.assertIn("\n[3] a\n", rest)


class PTTreeTestCase(common.PyTablesTestCase):
    """Test ptdump"""

    @patch.object(pttree.tb, "open_file")
    @patch.object(pttree, "get_tree_str")
    @patch("sys.stdout", new_callable=StringIO)
    def test_paths_windows(self, _, mock_get_tree_str, mock_open_file):
        """Checking handling of windows filenames: test gh-616"""

        # this filename has a semi-colon to check for
        # regression of gh-616 (in pttree)
        src_fn = "D:\\window~1\\path\\000\\pttree"
        src_path = "/"

        argv = ["pttree", src_fn + ":" + src_path]
        with patch.object(sys, "argv", argv):
            pttree.main()

        args, _ = mock_open_file.call_args_list[0]
        self.assertEqual(args, (src_fn, "r"))


class PTTreeLeafTestCase(common.TempFileMixin, common.PyTablesTestCase):
    """Test pttree with a single node as the root."""

    def test_array(self):
        self.h5file.create_array("/", "data", [1, 2, 3])
        tree = pttree.get_tree_str(self.h5file, "/data", print_shape=True)
        self.assertIn("data (Array)", tree)
        self.assertIn("shape=(3,)", tree)
        self.assertIn("Total branch leaves:    1", tree)

    def test_table(self):
        table = self.h5file.create_table("/", "table", {"x": tb.Int32Col()})
        table.append([(1,), (2,)])
        table.flush()
        tree = pttree.get_tree_str(self.h5file, "/table")
        self.assertIn("table (Table)", tree)
        self.assertIn("Total branch leaves:    1", tree)

    def test_variable_length_strings(self):
        h5fname = common.test_filename("vlstrings.h5")
        with (
            tb.open_file(h5fname) as h5file,
            self.assertWarnsRegex(UserWarning, "size_on_disk"),
        ):
            tree = pttree.get_tree_str(h5file, "/", print_size=True)
        # There is no wrong size, neither of the leaf nor in the total.
        self.assertIn("--ascii (Array)\n+--blosc2 (CArray)\n", tree)
        self.assertIn("Total branch leaves:    0", tree)


class PTTreeEmptyTestCase(common.TempFileMixin, common.PyTablesTestCase):
    """Test pttree on files that hold no data."""

    def check_tree(self, *expected, where="/"):
        tree = pttree.get_tree_str(self.h5file, where)
        for text in expected:
            self.assertIn(text, tree)
        self.assertIn("Mean compression ratio: n/a", tree)

    def test_empty_file(self):
        self.check_tree("/ (RootGroup)", "Total branch leaves:    0")

    def test_empty_group(self):
        self.h5file.create_group("/", "group")
        self.check_tree("group (Group)", where="/group")

    def test_empty_table(self):
        self.h5file.create_table("/", "table", {"x": tb.Int32Col()})
        self.check_tree("table (Table)", "disk=0.0B [ 0.0%]")

    def test_soft_link(self):
        self.h5file.create_soft_link("/", "link", "/missing")
        self.check_tree("link (SoftLink)", "softlink --> /missing")

    def test_link_root(self):
        self.h5file.create_soft_link("/", "link", "/missing")
        self.check_tree(
            "link (SoftLink)", "softlink --> /missing", where="/link"
        )

    def test_vlarray(self):
        vlarray = self.h5file.create_vlarray("/", "vlarray", tb.Int32Atom())
        vlarray.append([1, 2])
        with self.assertWarnsRegex(UserWarning, "size_on_disk"):
            self.check_tree("vlarray (VLArray)")


def suite():
    the_suite = common.unittest.TestSuite()

    the_suite.addTest(common.make_suite(PTRepackTestCase))
    the_suite.addTest(common.make_suite(PTRepackNonRecursiveTestCase))
    the_suite.addTest(common.make_suite(PTDumpTestCase))
    the_suite.addTest(common.make_suite(PTDumpRangeTestCase))
    the_suite.addTest(common.make_suite(PTDumpInvalidStringsTestCase))
    the_suite.addTest(common.make_suite(PTTreeTestCase))
    the_suite.addTest(common.make_suite(PTTreeLeafTestCase))
    the_suite.addTest(common.make_suite(PTTreeEmptyTestCase))

    return the_suite


if __name__ == "__main__":
    print_versions()
    common.parse_argv(sys.argv)
    common.unittest.main(defaultTest="suite")
