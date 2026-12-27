import sys
import ntpath
from io import StringIO
from unittest.mock import patch

import tables as tb
from tests import common
from tables.utils import print_versions
from tables.scripts import ptdump, pttree, ptrepack


class PTRepackTestCase(common.PyTablesTestCase):
    """Test ptrepack"""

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

    @patch("os.path.splitdrive", ntpath.splitdrive)
    @patch.object(ptrepack, "copy_leaf")
    @patch.object(ptrepack.tb, "open_file")
    def test_paths_windows_no_node(self, mock_open_file, mock_copy_leaf):
        """Checking a drive letter without a node path: test gh-133"""

        src_fn = "D:\\path\\infile.h5"
        dst_fn = "C:/path/outfile.h5"

        for src, dst in (
            (src_fn, dst_fn),
            (src_fn + ":", dst_fn),
            (src_fn, dst_fn + ":/"),
        ):
            with self.subTest(src=src, dst=dst):
                mock_open_file.reset_mock()
                mock_copy_leaf.reset_mock()
                with patch.object(sys, "argv", ["ptrepack", src, dst]):
                    ptrepack.main()

                args, _ = mock_open_file.call_args_list[0]
                self.assertEqual(args, (src_fn, "r"))

                args, _ = mock_copy_leaf.call_args_list[0]
                self.assertEqual(args, (src_fn, dst_fn, "/", "/"))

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

    @patch("os.path.splitdrive", ntpath.splitdrive)
    @patch.object(ptdump.tb, "open_file")
    @patch("sys.stdout", new_callable=StringIO)
    def test_paths_windows_no_node(self, _, mock_open_file):
        """Checking a drive letter without a node path: test gh-133"""

        src_fn = "D:\\path\\ptdump.h5"
        with patch.object(sys, "argv", ["ptdump", src_fn]):
            ptdump.main()

        mock_open_file.assert_called_once_with(src_fn, "r", allow_pickle=False)
        h5file = mock_open_file.return_value
        h5file.get_node.assert_called_once_with("/")

    @patch.object(ptdump.tb, "open_file")
    @patch("sys.stdout", new_callable=StringIO)
    def test_allow_pickle(self, _, mock_open_file):
        """Checking the trusted-file command-line opt-in."""

        src_fn = "trusted.h5"
        argv = ["ptdump", "--allow-pickle", src_fn]
        with patch.object(sys, "argv", argv):
            ptdump.main()

        mock_open_file.assert_called_once_with(src_fn, "r", allow_pickle=True)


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

    @patch("os.path.splitdrive", ntpath.splitdrive)
    @patch.object(pttree.tb, "open_file")
    @patch.object(pttree, "get_tree_str")
    @patch("sys.stdout", new_callable=StringIO)
    def test_paths_windows_no_node(self, _, mock_get_tree_str, mock_open_file):
        """Checking a drive letter without a node path: test gh-133"""

        src_fn = "D:\\path\\pttree.h5"
        with patch.object(sys, "argv", ["pttree", src_fn]):
            pttree.main()

        args, _ = mock_open_file.call_args_list[0]
        self.assertEqual(args, (src_fn, "r"))
        args, _ = mock_get_tree_str.call_args_list[0]
        self.assertEqual(args[1], "/")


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

    def test_vlarray(self):
        vlarray = self.h5file.create_vlarray("/", "vlarray", tb.Int32Atom())
        vlarray.append([1, 2])
        with self.assertWarnsRegex(UserWarning, "size_on_disk"):
            self.check_tree("vlarray (VLArray)")


def suite():
    theSuite = common.unittest.TestSuite()

    theSuite.addTest(common.make_suite(PTRepackTestCase))
    theSuite.addTest(common.make_suite(PTDumpTestCase))
    theSuite.addTest(common.make_suite(PTTreeTestCase))
    theSuite.addTest(common.make_suite(PTTreeEmptyTestCase))

    return theSuite


if __name__ == "__main__":
    print_versions()
    common.parse_argv(sys.argv)
    common.unittest.main(defaultTest="suite")
