"""Test module for different kind of links under PyTables."""

import os
import re
import sys
import shutil
import tempfile
import warnings
import subprocess
from pathlib import Path
from unittest import mock
from itertools import islice

import tables as tb
from tests import common
from tables.utils import print_versions
from tables.scripts import ptrepack


# Test for hard links
class HardLinkTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def setUp(self):
        super().setUp()
        self._createFile()

    def _createFile(self):
        self.h5file.create_array("/", "arr1", [1, 2])
        group1 = self.h5file.create_group("/", "group1")
        arr2 = self.h5file.create_array(group1, "arr2", [1, 2, 3])
        lgroup1 = self.h5file.create_hard_link("/", "lgroup1", "/group1")
        self.assertIsNotNone(lgroup1)
        larr1 = self.h5file.create_hard_link(group1, "larr1", "/arr1")
        self.assertIsNotNone(larr1)
        larr2 = self.h5file.create_hard_link("/", "larr2", arr2)
        self.assertIsNotNone(larr2)

    def test00_create(self):
        """Creating hard links."""

        self._checkEqualityGroup(
            self.h5file.root.group1, self.h5file.root.lgroup1, hardlink=True
        )
        self._checkEqualityLeaf(
            self.h5file.root.arr1, self.h5file.root.group1.larr1, hardlink=True
        )
        self._checkEqualityLeaf(
            self.h5file.root.lgroup1.arr2,
            self.h5file.root.larr2,
            hardlink=True,
        )

    def test01_open(self):
        """Opening a file with hard links."""

        self._reopen()
        self._checkEqualityGroup(
            self.h5file.root.group1, self.h5file.root.lgroup1, hardlink=True
        )
        self._checkEqualityLeaf(
            self.h5file.root.arr1, self.h5file.root.group1.larr1, hardlink=True
        )
        self._checkEqualityLeaf(
            self.h5file.root.lgroup1.arr2,
            self.h5file.root.larr2,
            hardlink=True,
        )

    def test02_removeLeaf(self):
        """Removing a hard link to a Leaf."""

        # First delete the initial link
        self.h5file.root.arr1.remove()
        self.assertNotIn("/arr1", self.h5file)
        # The second link should still be there
        if common.verbose:
            print("Remaining link:", self.h5file.root.group1.larr1)
        self.assertIn("/group1/larr1", self.h5file)
        # Remove the second link
        self.h5file.root.group1.larr1.remove()
        self.assertNotIn("/group1/larr1", self.h5file)

    def test03_removeGroup(self):
        """Removing a hard link to a Group."""

        if common.verbose:
            print("Original object tree:", self.h5file)
        # First delete the initial link
        self.h5file.root.group1._f_remove(force=True)
        self.assertNotIn("/group1", self.h5file)
        # The second link should still be there
        if common.verbose:
            print("Remaining link:", self.h5file.root.lgroup1)
            print("Object tree:", self.h5file)
        self.assertIn("/lgroup1", self.h5file)
        # Remove the second link
        self.h5file.root.lgroup1._g_remove(recursive=True)
        self.assertNotIn("/lgroup1", self.h5file)
        if common.verbose:
            print("Final object tree:", self.h5file)


class HardLinkTraversalTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def _check_walks(self, groups, nodes, arrays, where="/"):
        for reopen in (False, True):
            if reopen:
                self._reopen()
            group = self.h5file.get_node(where)
            walks = [
                (self.h5file.walk_groups(where), groups),
                (group._f_walk_groups(), groups),
                (self.h5file.walk_nodes(where, "Group"), groups),
                (group._f_walknodes("Group"), groups),
                (self.h5file.walk_nodes(where), nodes),
                (group._f_walknodes(), nodes[1:]),
            ]
            for classname in ("Leaf", "Array"):
                walks.extend(
                    [
                        (self.h5file.walk_nodes(where, classname), arrays),
                        (group._f_walknodes(classname), arrays),
                    ]
                )
            for index, (walk, expected) in enumerate(walks):
                with self.subTest(reopen=reopen, walker=index):
                    # Bound the old infinite walk so a regression fails safely.
                    paths = [
                        node._v_pathname
                        for node in islice(walk, len(expected) + 1)
                    ]
                    self.assertEqual(paths, expected)

    def test_self_link(self):
        group = self.h5file.create_group("/", "group")
        self.h5file.create_array(group, "data", [1, 2, 3])
        self.h5file.create_hard_link(group, "self", group)
        self._check_walks(
            ["/", "/group", "/group/self"],
            ["/", "/group", "/group/data", "/group/self"],
            ["/group/data"],
        )

    def test_link_to_root(self):
        group = self.h5file.create_group("/", "group")
        self.h5file.create_array(group, "data", [1, 2, 3])
        self.h5file.create_hard_link(group, "back", "/")
        self._check_walks(
            ["/", "/group", "/group/back"],
            ["/", "/group", "/group/back", "/group/data"],
            ["/group/data"],
        )

    def test_two_group_cycle(self):
        group = self.h5file.create_group("/", "group")
        child = self.h5file.create_group(group, "child")
        self.h5file.create_array(child, "data", [1, 2, 3])
        self.h5file.create_hard_link(child, "back", group)
        self._check_walks(
            ["/", "/group", "/group/child", "/group/child/back"],
            [
                "/",
                "/group",
                "/group/child",
                "/group/child/back",
                "/group/child/data",
            ],
            ["/group/child/data"],
        )

    def test_shared_descendants(self):
        group = self.h5file.create_group("/", "group")
        child = self.h5file.create_group(group, "child")
        self.h5file.create_array(child, "data", [1, 2, 3])
        self.h5file.create_hard_link("/", "alias", group)
        self.h5file.create_hard_link("/", "shared", child)
        self._check_walks(
            [
                "/",
                "/alias",
                "/group",
                "/shared",
                "/group/child",
                "/alias/child",
            ],
            [
                "/",
                "/alias",
                "/group",
                "/shared",
                "/alias/child",
                "/group/child",
                "/shared/data",
                "/group/child/data",
                "/alias/child/data",
            ],
            ["/shared/data", "/group/child/data", "/alias/child/data"],
        )

    def test_start_at_alias(self):
        group = self.h5file.create_group("/", "group")
        self.h5file.create_array(group, "data", [1, 2, 3])
        self.h5file.create_hard_link(group, "self", group)
        self.h5file.create_hard_link("/", "alias", group)
        for where in ("/group", "/alias", "/alias/self"):
            with self.subTest(where=where):
                self._check_walks(
                    [where, where + "/self"],
                    [where, where + "/data", where + "/self"],
                    [where + "/data"],
                    where,
                )

    def test_ptdump(self):
        # Keep the inherited cwd and environment, including relative
        # PYTHONPATH.
        # A local fixture also gives the CLI a relative file name on Windows.
        with tempfile.TemporaryDirectory(dir=".") as dirname:
            filename = Path(os.path.relpath(dirname)) / "cycle.h5"
            with tb.open_file(filename, "w") as h5file:
                group = h5file.create_group("/", "group")
                h5file.create_array(group, "data", [1, 2, 3])
                h5file.create_hard_link(group, "self", group)
            for sort in (False, True):
                with self.subTest(sort=sort):
                    args = [
                        sys.executable,
                        "-c",
                        (
                            "from tables.scripts.ptdump import main; "
                            "import sys; sys.exit(main())"
                        ),
                    ]
                    if sort:
                        args.append("-s")
                    args.append(str(filename))
                    try:
                        result = subprocess.run(
                            args,
                            check=False,
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                    except subprocess.TimeoutExpired:
                        self.fail(
                            "ptdump did not terminate within ten seconds"
                        )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    paths = [
                        line.split()[0] for line in result.stdout.splitlines()
                    ]
                    self.assertEqual(
                        paths, ["/", "/group", "/group/data", "/group/self"]
                    )


class SkippedHardLinkTestCase(common.TempFileMixin, common.PyTablesTestCase):
    """Test the copy of hard links to a node that can not be copied."""

    def setUp(self):
        super().setUp()
        self.h5file.close()
        self.source = self._getTempFileName()
        self.addCleanup(os.remove, self.source)
        shutil.copy(common.test_filename("smpl_unsupptype.h5"), self.source)

    def create_links(self, *links):
        """Add hard `links` to the unsupported node of the source file."""
        with (
            tb.open_file(self.source, "a") as h5file,
            warnings.catch_warnings(),
        ):
            # Every link opens as an `UnImplemented` node.
            warnings.filterwarnings("ignore", "problems loading leaf")
            for link in links:
                where, name = link.rsplit("/", 1)
                h5file.create_hard_link(
                    where or "/", name, "/CompoundChunked", createparents=True
                )

    def create_pair(self, where, data):
        """Add an array with two hard links, which can be copied."""
        with tb.open_file(self.source, "a") as h5file:
            array = h5file.create_array(where, "pair1", data)
            h5file.create_hard_link(where, "pair2", array)

    def check_pair(self, where, data):
        """Check that the pair was copied, and as one object."""
        pair1, pair2 = where.pair1, where.pair2
        self.assertEqual(pair1[:], data)
        self.assertEqual(pair2[:], data)
        self.assertEqual(pair1._get_obj_info(), pair2._get_obj_info())
        self.assertEqual(pair1._get_obj_info().rc, 2)

    def copy_children(self):
        with (
            tb.open_file(self.source) as source,
            tb.open_file(self.h5fname, "a") as target,
        ):
            source.root._f_copy_children(
                target.root, overwrite=True, recursive=True, use_hardlinks=True
            )

    def ptrepack(self, option="--overwrite-nodes", node="/"):
        source, target = f"{self.source}:{node}", f"{self.h5fname}:{node}"
        argv = ["ptrepack", option, source, target]
        with mock.patch.object(sys, "argv", argv):
            ptrepack.main()

    def get_skipped(self, copy, **kwargs):
        """Get the paths of the nodes that `copy` skips with a warning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", "problems loading leaf")
            warnings.filterwarnings("always", "UnImplemented node")
            copy(**kwargs)
        messages = "\n".join(str(warning.message) for warning in caught)
        return sorted(re.findall("node '(.*)' does not know how", messages))

    def test_fresh_target(self):
        # The pairs come after the skipped nodes.
        self.create_links("/group/link1", "/group/link2", "/link")
        self.create_pair("/", [1, 2])
        self.create_pair("/group", [3, 4])
        links = ["/CompoundChunked", "/group/link1", "/group/link2", "/link"]
        for copy in (self.copy_children, self.ptrepack):
            with self.subTest(copy=copy.__name__):
                tb.open_file(self.h5fname, "w").close()
                skipped = self.get_skipped(copy)
                with tb.open_file(self.h5fname) as h5file:
                    self.assertEqual(len(list(h5file)), 6)
                    self.check_pair(h5file.root, [1, 2])
                    self.check_pair(h5file.root.group, [3, 4])
                self.assertEqual(skipped, links)

    def test_occupied_target(self):
        # A node which has the name of a skipped one is not its copy.
        self.create_links("/link")
        for copy in (self.copy_children, self.ptrepack):
            with self.subTest(copy=copy.__name__):
                with tb.open_file(self.h5fname, "w") as h5file:
                    h5file.create_array("/", "CompoundChunked", [1, 2])
                skipped = self.get_skipped(copy)
                with tb.open_file(self.h5fname) as h5file:
                    paths = [node._v_pathname for node in h5file]
                    self.assertEqual(paths, ["/", "/CompoundChunked"])
                    self.assertEqual(h5file.root.CompoundChunked[:], [1, 2])
                self.assertEqual(skipped, ["/CompoundChunked", "/link"])

    def test_soft_links(self):
        # A soft link is not a copy of its target.  Its group is copied first
        # and has other nodes with the names of the targets.
        names = ["CompoundChunked", "pair1"]
        self.create_links("/link")
        self.create_pair("/", [1, 2])
        with tb.open_file(self.source, "a") as h5file:
            group = h5file.create_group("/", "group")
            for name in names:
                h5file.create_array(group, name, [0])
                h5file.create_soft_link(group, f"soft_{name}", f"/{name}")
            h5file.create_soft_link(group, "dangling", "/nowhere")
        for copy in (self.copy_children, self.ptrepack):
            with self.subTest(copy=copy.__name__):
                tb.open_file(self.h5fname, "w").close()
                skipped = self.get_skipped(copy)
                with tb.open_file(self.h5fname) as h5file:
                    root = h5file.root
                    self.assertEqual(
                        sorted(root._v_children), ["group", "pair1", "pair2"]
                    )
                    self.check_pair(root, [1, 2])
                    for name in names:
                        self.assertEqual(root.group._v_children[name][:], [0])
                        link = root.group._v_links[f"soft_{name}"]
                        self.assertEqual(link.target, f"/{name}")
                    self.assertIn("dangling", root.group._v_links)
                self.assertEqual(skipped, ["/CompoundChunked", "/link"])

    def test_upgrade_flavors(self):
        # Flavors are only upgraded if the source has an old format version.
        node = "/CompoundChunked"
        for version in ("1.6", "2.0"):
            with self.subTest(version=version):
                with tb.open_file(self.source, "a") as h5file:
                    h5file.root._v_attrs._g__setattr(
                        "PYTABLES_FORMAT_VERSION", version
                    )
                with tb.open_file(self.source) as h5file:
                    self.assertEqual(h5file.format_version, version)
                try:
                    skipped = self.get_skipped(
                        self.ptrepack, option="--upgrade-flavors", node=node
                    )
                finally:
                    # ptrepack leaves its files open if it fails.
                    for h5file in list(tb.file._open_files.handlers):
                        h5file.close()
                self.assertEqual(skipped, [node])
                with tb.open_file(self.h5fname) as h5file:
                    self.assertNotIn(node, h5file)


# Test for soft links
class SoftLinkTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def setUp(self):
        super().setUp()
        self._createFile()

    def _createFile(self):
        self.h5file.create_array("/", "arr1", [1, 2])
        group1 = self.h5file.create_group("/", "group1")
        arr2 = self.h5file.create_array(group1, "arr2", [1, 2, 3])
        lgroup1 = self.h5file.create_soft_link("/", "lgroup1", "/group1")
        self.assertIsNotNone(lgroup1)
        larr1 = self.h5file.create_soft_link(group1, "larr1", "/arr1")
        self.assertIsNotNone(larr1)
        larr2 = self.h5file.create_soft_link("/", "larr2", arr2)
        self.assertIsNotNone(larr2)

    def test00_create(self):
        """Creating soft links."""

        self._checkEqualityGroup(
            self.h5file.root.group1, self.h5file.root.lgroup1()
        )
        self._checkEqualityLeaf(
            self.h5file.root.arr1, self.h5file.root.group1.larr1()
        )
        self._checkEqualityLeaf(
            self.h5file.root.lgroup1().arr2, self.h5file.root.larr2()
        )

    def test01_open(self):
        """Opening a file with soft links."""

        self._reopen()
        self._checkEqualityGroup(
            self.h5file.root.group1, self.h5file.root.lgroup1()
        )
        self._checkEqualityLeaf(
            self.h5file.root.arr1, self.h5file.root.group1.larr1()
        )
        self._checkEqualityLeaf(
            self.h5file.root.lgroup1().arr2, self.h5file.root.larr2()
        )

    def test02_remove(self):
        """Removing a soft link."""

        # First delete the referred link
        self.h5file.root.arr1.remove()
        self.assertNotIn("/arr1", self.h5file)
        # The soft link should still be there (but dangling)
        if common.verbose:
            print("Dangling link:", self.h5file.root.group1.larr1)
        self.assertIn("/group1/larr1", self.h5file)
        # Remove the soft link itself
        self.h5file.root.group1.larr1.remove()
        self.assertNotIn("/group1/larr1", self.h5file)

    def test02_is_dangling(self):
        """Checking whether a soft link is dangling."""

        root = self.h5file.root
        relative = self.h5file.create_soft_link("/group1", "rel", "arr2")
        self.assertFalse(root.larr2.is_dangling())
        self.assertFalse(relative.is_dangling())

        root.group1.arr2.remove()
        self.assertTrue(root.larr2.is_dangling())
        self.assertTrue(relative.is_dangling())
        self.assertFalse(hasattr(root.larr2, "shape"))
        with self.assertRaises(tb.NoSuchNodeError):
            root.larr2[0]

    def test03_copy(self):
        """Copying a soft link."""

        # Copy the link into another location
        root = self.h5file.root
        lgroup1 = root.lgroup1
        lgroup2 = lgroup1.copy("/", "lgroup2")
        self.assertIn("/lgroup1", self.h5file)
        self.assertIn("/lgroup2", self.h5file)
        self.assertIn("lgroup2", root._v_children)
        self.assertIn("lgroup2", root._v_links)
        if common.verbose:
            print("Copied link:", lgroup2)
        # Remove the first link
        lgroup1.remove()
        self._checkEqualityGroup(
            self.h5file.root.group1, self.h5file.root.lgroup2()
        )

    def test03_copy_group(self):
        """Copying a group with a soft link."""

        self.h5file.copy_node("/group1", "/", "group2", recursive=True)
        group2 = self.h5file.root.group2
        self.assertEqual(sorted(group2._v_children), ["arr2", "larr1"])
        self.assertEqual(list(group2._v_links), ["larr1"])
        group2.larr1.remove()
        self.assertNotIn("/group2/larr1", self.h5file)

    def test03_copy_same_name(self):
        """Copying a soft link to another group without a new name."""

        group2 = self.h5file.create_group("/", "group2")
        larr1 = self.h5file.root.group1.larr1.copy(group2)
        self.assertEqual(larr1._v_pathname, "/group2/larr1")
        self.assertEqual(list(group2._v_links), ["larr1"])

    def test03_overwrite(self):
        """Overwrite a soft link."""

        # Copy the link into another location
        root = self.h5file.root
        lgroup1 = root.lgroup1
        lgroup2 = lgroup1.copy("/", "lgroup2")
        lgroup2 = lgroup1.copy("/", "lgroup2", overwrite=True)
        self.assertIn("/lgroup1", self.h5file)
        self.assertIn("/lgroup2", self.h5file)
        self.assertIn("lgroup2", root._v_children)
        self.assertIn("lgroup2", root._v_links)
        if common.verbose:
            print("Copied link:", lgroup2)
        # Remove the first link
        lgroup1.remove()
        self._checkEqualityGroup(
            self.h5file.root.group1, self.h5file.root.lgroup2()
        )

    def test04_move(self):
        """Moving a soft link."""

        # Move the link into another location
        lgroup1 = self.h5file.root.lgroup1
        group2 = self.h5file.create_group("/", "group2")
        lgroup1.move(group2, "lgroup2")
        lgroup2 = self.h5file.root.group2.lgroup2
        if common.verbose:
            print("Moved link:", lgroup2)
        self.assertNotIn("/lgroup1", self.h5file)
        self.assertIn("/group2/lgroup2", self.h5file)
        self._checkEqualityGroup(
            self.h5file.root.group1, self.h5file.root.group2.lgroup2()
        )

    def test05_rename(self):
        """Renaming a soft link."""

        # Rename the link
        lgroup1 = self.h5file.root.lgroup1
        lgroup1.rename("lgroup2")
        lgroup2 = self.h5file.root.lgroup2
        if common.verbose:
            print("Moved link:", lgroup2)
        self.assertNotIn("/lgroup1", self.h5file)
        self.assertIn("/lgroup2", self.h5file)
        self._checkEqualityGroup(
            self.h5file.root.group1, self.h5file.root.lgroup2()
        )

    def test06a_relative_path(self):
        """Using soft links with relative paths."""

        # Create new group
        self.h5file.create_group("/group1", "group3")
        # ... and relative link
        lgroup3 = self.h5file.create_soft_link("/group1", "lgroup3", "group3")
        if common.verbose:
            print("Relative path link:", lgroup3)
        self.assertIn("/group1/lgroup3", self.h5file)
        self._checkEqualityGroup(
            self.h5file.root.group1.group3, self.h5file.root.group1.lgroup3()
        )

    def test06b_relative_path(self):
        """Using soft links with relative paths (./ version)"""

        # Create new group
        self.h5file.create_group("/group1", "group3")
        # ... and relative link
        lgroup3 = self.h5file.create_soft_link(
            "/group1", "lgroup3", "./group3"
        )
        if common.verbose:
            print("Relative path link:", lgroup3)
        self.assertIn("/group1/lgroup3", self.h5file)
        self._checkEqualityGroup(
            self.h5file.root.group1.group3, self.h5file.root.group1.lgroup3()
        )

    def test07_walkNodes(self):
        """Checking `walk_nodes` with `classname` option."""

        links = [
            node._v_pathname
            for node in self.h5file.walk_nodes("/", classname="Link")
        ]
        if common.verbose:
            print("detected links (classname='Link'):", links)
        self.assertEqual(links, ["/larr2", "/lgroup1", "/group1/larr1"])
        links = [
            node._v_pathname
            for node in self.h5file.walk_nodes("/", classname="SoftLink")
        ]
        if common.verbose:
            print("detected links (classname='SoftLink'):", links)
        self.assertEqual(links, ["/larr2", "/lgroup1", "/group1/larr1"])

    def test08__v_links(self):
        """Checking `Group._v_links`."""

        links = list(self.h5file.root._v_links)
        if common.verbose:
            print("detected links (under root):", links)
        self.assertEqual(len(links), 2)
        links = list(self.h5file.root.group1._v_links)
        if common.verbose:
            print("detected links (under /group1):", links)
        self.assertEqual(links, ["larr1"])

    def test09_link_to_link(self):
        """Checking linked links."""

        # Create a link to another existing link
        lgroup2 = self.h5file.create_soft_link("/", "lgroup2", "/lgroup1")
        # Dereference it once:
        self.assertIs(lgroup2(), self.h5file.get_node("/lgroup1"))
        if common.verbose:
            print("First dereference is correct:", lgroup2())
        # Dereference it twice:
        self.assertIs(lgroup2()(), self.h5file.get_node("/group1"))
        if common.verbose:
            print("Second dereference is correct:", lgroup2()())

    def test10_copy_link_to_file(self):
        """Checking copying a link to another file."""

        fname = tempfile.mktemp(".h5")
        h5f = tb.open_file(fname, "a")
        h5f.create_array("/", "arr1", [1, 2])
        h5f.create_group("/", "group1")
        lgroup1 = self.h5file.root.lgroup1
        lgroup1_ = lgroup1.copy(h5f.root, "lgroup1")
        self.assertIn("/lgroup1", self.h5file)
        self.assertIn("/lgroup1", h5f)
        self.assertIn(lgroup1_, h5f)
        if common.verbose:
            print("Copied link:", lgroup1_, "in:", lgroup1_._v_file.filename)
        h5f.close()
        Path(fname).unlink()

    def test11_direct_attribute_access(self):
        """Check direct get/set attributes via link-->target.attribute"""

        larr1 = self.h5file.get_node("/lgroup1/larr1")
        arr1 = self.h5file.get_node("/arr1")
        # get
        self.assertEqual(larr1.shape, (2,))
        self.assertEqual(larr1[:], [1, 2])
        # set
        larr1[0] = -1
        self.assertEqual(arr1[:], [-1, 2])

    def test12_access_child_node_attributes(self):
        """Check get/set attributes via link-->target.child.attribute"""

        lgroup1 = self.h5file.get_node("/lgroup1")
        arr2 = self.h5file.get_node("/group1/arr2")
        # get child attribute
        self.assertEqual(lgroup1.arr2[:], [1, 2, 3])
        # set child attribute
        lgroup1.arr2[0] = -1
        self.assertEqual(arr2[:], [-1, 2, 3])

    def test13_direct_attribute_access_via_chained_softlinks(self):
        """Check get/set access via link2-->link1-->target.child.attribute"""

        self.h5file.get_node("/lgroup1")
        arr2 = self.h5file.get_node("/group1/arr2")
        # multiple chained links
        l_lgroup1 = self.h5file.create_soft_link("/", "l_lgroup1", "/lgroup1")
        # get child attribute
        self.assertEqual(l_lgroup1.arr2[:], [1, 2, 3])
        # set child attribute
        l_lgroup1.arr2[0] = -1
        self.assertEqual(arr2[:], [-1, 2, 3])

    def test14_child_of_softlink_to_group(self):
        """Create an array whose parent is a softlink to another group"""

        self.h5file.get_node("/group1")
        lgroup1 = self.h5file.get_node("/lgroup1")
        self.h5file.create_array(lgroup1, "new_arr", obj=[1, 2, 3])
        new_arr2 = self.h5file.get_node("/group1/new_arr")
        self.assertEqual(new_arr2[:], [1, 2, 3])

    def test_str(self):
        s = str(self.h5file)
        self.assertEqual(len(re.findall(r"\(SoftLink\)", s)), 3)
        self.assertEqual(len(re.findall(r"\(dangling\)", s)), 0)

    def test_str_with_dangling_link(self):
        self.h5file.root.group1.arr2.remove()
        s = str(self.h5file)
        self.assertEqual(len(re.findall(r"\(SoftLink\)", s)), 3)
        self.assertEqual(len(re.findall(r"\(dangling\)", s)), 1)


# Test for external links
@common.unittest.skipIf(
    tb.file._FILE_OPEN_POLICY == "strict", 'FILE_OPEN_POLICY = "strict"'
)
class ExternalLinkTestCase(common.TempFileMixin, common.PyTablesTestCase):
    def setUp(self):
        super().setUp()

        self.extfname = tempfile.mktemp(".h5")
        self.exth5file = tb.open_file(self.extfname, "w")
        self._createFile()

    def tearDown(self):
        """Remove ``extfname``."""

        extfname = self.extfname
        self.exth5file.close()
        super().tearDown()

        # open_files = tables.file._open_files
        # if self.extfname in open_files:
        #     #assert False
        #     for handler in open_files.get_handlers_by_name(self.extfname):
        #         handler.close()

        Path(extfname).unlink()  # comment this for debugging purposes only

    def _createFile(self):
        self.h5file.create_array("/", "arr1", [1, 2])
        group1 = self.h5file.create_group("/", "group1")
        self.h5file.create_array(group1, "arr2", [1, 2, 3])

        # The external file
        extarr1 = self.exth5file.create_array("/", "arr1", [1, 2])
        self.assertIsNotNone(extarr1)
        extgroup1 = self.exth5file.create_group("/", "group1")
        extarr2 = self.exth5file.create_array(extgroup1, "arr2", [1, 2, 3])

        # Create external links
        lgroup1 = self.h5file.create_external_link(
            "/", "lgroup1", f"{self.extfname}:/group1"
        )
        self.assertIsNotNone(lgroup1)
        larr1 = self.h5file.create_external_link(
            group1, "larr1", f"{self.extfname}:/arr1"
        )
        self.assertIsNotNone(larr1)
        larr2 = self.h5file.create_external_link("/", "larr2", extarr2)
        self.assertIsNotNone(larr2)

        # Re-open the external file in 'r'ead-only mode
        self.exth5file.close()
        self.exth5file = tb.open_file(self.extfname, "r")

    def test00_create(self):
        """Creating soft links."""

        self._checkEqualityGroup(
            self.exth5file.root.group1, self.h5file.root.lgroup1()
        )
        self._checkEqualityLeaf(
            self.exth5file.root.arr1, self.h5file.root.group1.larr1()
        )
        self._checkEqualityLeaf(
            self.h5file.root.lgroup1().arr2, self.h5file.root.larr2()
        )

    def test01_open(self):
        """Opening a file with soft links."""

        self._reopen()
        self._checkEqualityGroup(
            self.exth5file.root.group1, self.h5file.root.lgroup1()
        )
        self._checkEqualityLeaf(
            self.exth5file.root.arr1, self.h5file.root.group1.larr1()
        )
        self._checkEqualityLeaf(
            self.h5file.root.lgroup1().arr2, self.h5file.root.larr2()
        )

    def test02_remove(self):
        """Removing an external link."""

        # Re-open the external file in 'a'ppend mode
        self.exth5file.close()
        self.exth5file = tb.open_file(self.extfname, "a")

        # First delete the referred link
        self.exth5file.root.arr1.remove()
        self.assertNotIn("/arr1", self.exth5file)

        # The external link should still be there (but dangling)
        if common.verbose:
            print("Dangling link:", self.h5file.root.group1.larr1)
        self.assertIn("/group1/larr1", self.h5file)

        # Remove the external link itself
        self.h5file.root.group1.larr1.remove()
        self.assertNotIn("/group1/larr1", self.h5file)

    def test03_copy(self):
        """Copying an external link."""

        # Copy the link into another location
        root = self.h5file.root
        lgroup1 = root.lgroup1
        lgroup2 = lgroup1.copy("/", "lgroup2")
        self.assertIn("/lgroup1", self.h5file)
        self.assertIn("/lgroup2", self.h5file)
        self.assertIn("lgroup2", root._v_children)
        self.assertIn("lgroup2", root._v_links)
        if common.verbose:
            print("Copied link:", lgroup2)

        # Remove the first link
        lgroup1.remove()
        self._checkEqualityGroup(
            self.exth5file.root.group1, self.h5file.root.lgroup2()
        )

    def test03_copy_group(self):
        """Copying a group with an external link."""

        self.h5file.copy_node("/group1", "/", "group2", recursive=True)
        group2 = self.h5file.root.group2
        self.assertEqual(sorted(group2._v_children), ["arr2", "larr1"])
        self.assertEqual(list(group2._v_links), ["larr1"])

    def test03_overwrite(self):
        """Overwrite an external link."""

        # Copy the link into another location
        root = self.h5file.root
        lgroup1 = root.lgroup1
        lgroup2 = lgroup1.copy("/", "lgroup2")
        lgroup2 = lgroup1.copy("/", "lgroup2", overwrite=True)
        self.assertIn("/lgroup1", self.h5file)
        self.assertIn("/lgroup2", self.h5file)
        self.assertIn("lgroup2", root._v_children)
        self.assertIn("lgroup2", root._v_links)
        if common.verbose:
            print("Copied link:", lgroup2)

        # Remove the first link
        lgroup1.remove()
        self._checkEqualityGroup(
            self.exth5file.root.group1, self.h5file.root.lgroup2()
        )

    def test04_move(self):
        """Moving an external link."""

        # Move the link into another location
        lgroup1 = self.h5file.root.lgroup1
        group2 = self.h5file.create_group("/", "group2")
        lgroup1.move(group2, "lgroup2")
        lgroup2 = self.h5file.root.group2.lgroup2
        if common.verbose:
            print("Moved link:", lgroup2)
        self.assertNotIn("/lgroup1", self.h5file)
        self.assertIn("/group2/lgroup2", self.h5file)
        self._checkEqualityGroup(
            self.exth5file.root.group1, self.h5file.root.group2.lgroup2()
        )

    def test05_rename(self):
        """Renaming an external link."""

        # Rename the link
        lgroup1 = self.h5file.root.lgroup1
        lgroup1.rename("lgroup2")
        lgroup2 = self.h5file.root.lgroup2
        if common.verbose:
            print("Moved link:", lgroup2)
        self.assertNotIn("/lgroup1", self.h5file)
        self.assertIn("/lgroup2", self.h5file)
        self._checkEqualityGroup(
            self.exth5file.root.group1, self.h5file.root.lgroup2()
        )

    def test07_walkNodes(self):
        """Checking `walk_nodes` with `classname` option."""

        # Create a new soft link
        self.h5file.create_soft_link("/group1", "lgroup3", "./group3")
        links = [
            node._v_pathname
            for node in self.h5file.walk_nodes("/", classname="Link")
        ]
        if common.verbose:
            print("detected links (classname='Link'):", links)
        self.assertEqual(
            links, ["/larr2", "/lgroup1", "/group1/larr1", "/group1/lgroup3"]
        )
        links = [
            node._v_pathname
            for node in self.h5file.walk_nodes("/", classname="ExternalLink")
        ]
        if common.verbose:
            print("detected links (classname='ExternalLink'):", links)
        self.assertEqual(links, ["/larr2", "/lgroup1", "/group1/larr1"])

    def test08__v_links(self):
        """Checking `Group._v_links`."""

        links = list(self.h5file.root._v_links)
        if common.verbose:
            print("detected links (under root):", links)
        self.assertEqual(len(links), 2)
        links = list(self.h5file.root.group1._v_links)
        if common.verbose:
            print("detected links (under /group1):", links)
        self.assertEqual(links, ["larr1"])

    def test09_umount(self):
        """Checking `umount()` method."""

        link = self.h5file.root.lgroup1
        self.assertIsNone(link.extfile)

        # Dereference an external node (and hence, 'mount' a file)
        enode = link()
        self.assertIsNotNone(enode)
        self.assertIsNotNone(link.extfile)

        # Umount the link
        link.umount()
        self.assertIsNone(link.extfile)

    def test10_copy_link_to_file(self):
        """Checking copying a link to another file."""

        h5fname2 = tempfile.mktemp(".h5")
        try:
            with tb.open_file(h5fname2, "a") as h5file2:
                h5file2.create_array("/", "arr1", [1, 2])
                h5file2.create_group("/", "group1")
                lgroup1 = self.h5file.root.lgroup1
                lgroup1_ = lgroup1.copy(h5file2.root, "lgroup1")
                self.assertIn("/lgroup1", self.h5file)
                self.assertIn("/lgroup1", h5file2)
                self.assertIn(lgroup1_, h5file2)
                if common.verbose:
                    print(
                        "Copied link:",
                        lgroup1_,
                        "in:",
                        lgroup1_._v_file.filename,
                    )
        finally:
            if Path(h5fname2).is_file():
                Path(h5fname2).unlink()

    def test11_copy_entire_file_with_hardlink_option(self):
        """Checking copying the entire file (that contains external links)
        in a similar way ptrepack does (with hardlink kwargs activated)"""

        h5fname2 = tempfile.mktemp(".h5")
        try:
            with tb.open_file(h5fname2, "a") as h5file2:
                self.h5file.root._f_copy_children(
                    h5file2.root, recursive=True, use_hardlinks=True
                )
                self.assertIn("/lgroup1", h5file2)
        finally:
            if Path(h5fname2).is_file():
                Path(h5fname2).unlink()

    def test12_outside_source_directory_raises(self):
        """External links cannot leave the source file's directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            uploads = base / "uploads"
            private = base / "private"
            nested = uploads / "nested"
            for directory in (uploads, private, nested):
                directory.mkdir()

            secret = private / "secret.h5"
            with tb.open_file(secret, "w") as secret_file:
                secret_file.create_array("/", "token", [b"PRIVATE-TOKEN"])

            inner = nested / "inner.h5"
            with tb.open_file(inner, "w") as inner_file:
                inner_file.create_array("/", "data", [1, 2])

            evil = uploads / "evil.h5"
            with tb.open_file(evil, "w") as evil_file:
                evil_file.create_external_link(
                    "/", "relative", "../private/secret.h5:/token"
                )
                evil_file.create_external_link(
                    "/", "absolute", f"{secret}:/token"
                )
                evil_file.create_external_link(
                    "/", "nested", "nested/inner.h5:/data"
                )

            with tb.open_file(evil, "r") as evil_file:
                for name in ("relative", "absolute"):
                    with (
                        self.subTest(name=name),
                        self.assertRaises(ValueError),
                    ):
                        getattr(evil_file.root, name)()
                # Targets below the source directory are still allowed.
                self.assertEqual(list(evil_file.root.nested()[:]), [1, 2])

    def test13_outside_source_directory_allowed(self):
        """allow_external_data permits leaving the source directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            uploads = base / "uploads"
            private = base / "private"
            uploads.mkdir()
            private.mkdir()

            secret = private / "secret.h5"
            with tb.open_file(secret, "w") as secret_file:
                secret_file.create_array("/", "token", [b"PRIVATE-TOKEN"])

            evil = uploads / "evil.h5"
            with tb.open_file(evil, "w") as evil_file:
                evil_file.create_external_link(
                    "/", "relative", "../private/secret.h5:/token"
                )
                evil_file.create_external_link(
                    "/", "absolute", f"{secret}:/token"
                )

            with tb.open_file(
                evil, "r", allow_external_data=True
            ) as evil_file:
                for name in ("relative", "absolute"):
                    with self.subTest(name=name):
                        self.assertEqual(
                            list(getattr(evil_file.root, name)()[:]),
                            [b"PRIVATE-TOKEN"],
                        )


def suite():
    """Return a test suite consisting of all the test cases in the module."""

    the_suite = common.unittest.TestSuite()

    the_suite.addTest(common.make_suite(HardLinkTestCase))
    the_suite.addTest(common.make_suite(HardLinkTraversalTestCase))
    the_suite.addTest(common.make_suite(SkippedHardLinkTestCase))
    the_suite.addTest(common.make_suite(SoftLinkTestCase))
    the_suite.addTest(common.make_suite(ExternalLinkTestCase))

    return the_suite


if __name__ == "__main__":
    print_versions()
    common.parse_argv(sys.argv)
    common.unittest.main(defaultTest="suite")
