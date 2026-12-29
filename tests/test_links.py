"""Test module for different kind of links under PyTables."""

import os
import re
import sys
import tempfile
import subprocess
from pathlib import Path
from itertools import islice

import tables as tb
from tests import common
from tables.utils import print_versions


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

    def test04_copy_with_hardlinks(self):
        """Copying the children of a group while keeping the hard links."""

        top = self.h5file.create_group("/", "top")
        self.h5file.create_array("/top/a", "x", [1], createparents=True)
        self.h5file.create_hard_link(top, "b", "/top/a")
        self.h5file.create_array(top, "c", [2])
        self.h5file.create_hard_link(top, "d", "/top/c")
        self.h5file.create_soft_link(top, "e", "/top/b")
        self.h5file.create_soft_link(top, "f", "/nonexistent")

        h5fname2 = tempfile.mktemp(".h5")
        self.addCleanup(Path(h5fname2).unlink, missing_ok=True)
        # Copy the links both as direct children and as deeper descendants.
        for where, dstwhere in (("/top", "/"), ("/", "/top")):
            stats = dict.fromkeys(
                ("groups", "leaves", "links", "hardlinks", "bytes"), 0
            )
            with (
                self.subTest(where=where),
                tb.open_file(h5fname2, "w") as h5file2,
            ):
                if where == "/":
                    for name in ("arr1", "group1", "larr2", "lgroup1"):
                        self.h5file.remove_node("/", name, recursive=True)
                self.h5file.get_node(where)._f_copy_children(
                    h5file2.root,
                    recursive=True,
                    use_hardlinks=True,
                    stats=stats,
                )
                new = h5file2.get_node(dstwhere)
                self._checkEqualityGroup(new.a, new.b, hardlink=True)
                self._checkEqualityLeaf(new.c, new.d, hardlink=True)
                self.assertEqual(list(new._v_links), ["e", "f"])
                self.assertEqual(new.e.target, "/top/b")
                self.assertEqual(new.f.target, "/nonexistent")
            self.assertEqual(stats["groups"], 1 + (where == "/"))
            self.assertEqual(stats["leaves"], 2)
            self.assertEqual(stats["links"], 2)
            self.assertEqual(stats["hardlinks"], 2)

    def test05_copy_cycles_with_hardlinks(self):
        """Copying groups that contain a hard link to themselves."""

        self.h5file.create_hard_link("/", "loop", "/")
        self.h5file.create_hard_link("/group1", "loop", "/group1")
        self.h5file.create_hard_link("/group1", "back", "/")
        paths = [node._v_pathname for node in self.h5file.walk_nodes("/")]

        h5fname2 = tempfile.mktemp(".h5")
        self.addCleanup(Path(h5fname2).unlink, missing_ok=True)
        self.h5file.copy_file(h5fname2, use_hardlinks=True)
        with tb.open_file(h5fname2) as h5file2:
            root = h5file2.root
            self._checkEqualityGroup(root, root.loop, hardlink=True)
            self._checkEqualityGroup(root, root.group1.back, hardlink=True)
            self._checkEqualityGroup(
                root.group1, root.group1.loop, hardlink=True
            )
            # Nothing is copied twice.
            self.assertEqual(
                [node._v_pathname for node in h5file2.walk_nodes("/")], paths
            )

        with tb.open_file(h5fname2, "w") as h5file2:
            new = self.h5file.copy_node(
                "/group1", h5file2.root, recursive=True, use_hardlinks=True
            )
            self._checkEqualityGroup(new, new.loop, hardlink=True)
            self._checkEqualityGroup(new, new.back.group1, hardlink=True)

    def test06_copy_cycles_in_same_file(self):
        """Copying a group with a hard link to a parent of the copy."""

        root = self.h5file.root
        self.h5file.create_hard_link("/group1", "up", "/")
        self.h5file.create_group("/", "new2")
        self.h5file.copy_node(
            "/group1", "/", "new1", recursive=True, use_hardlinks=True
        )
        self.h5file.copy_children(
            "/group1", "/new2", recursive=True, use_hardlinks=True
        )
        self._checkEqualityGroup(root.new1, root.new1.up.new1, hardlink=True)
        self._checkEqualityGroup(root.new2, root.new2.up.new2, hardlink=True)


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
        # Keep the inherited cwd and environment, including relative PYTHONPATH.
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

    theSuite = common.unittest.TestSuite()
    niter = 1
    # common.heavy = 1  # uncomment this only for testing purposes

    for i in range(niter):
        theSuite.addTest(common.make_suite(HardLinkTestCase))
        theSuite.addTest(common.make_suite(HardLinkTraversalTestCase))
        theSuite.addTest(common.make_suite(SoftLinkTestCase))
        theSuite.addTest(common.make_suite(ExternalLinkTestCase))

    return theSuite


if __name__ == "__main__":
    print_versions()
    common.parse_argv(sys.argv)
    common.unittest.main(defaultTest="suite")
