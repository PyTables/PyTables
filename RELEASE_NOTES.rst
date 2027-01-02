========================================
 Release notes for PyTables 3.12 series
========================================

:Author: PyTables Developers
:Contact: pytables-dev@googlegroups.com

.. py:currentmodule:: tables

Changes from 3.12.0 to 3.12.1
=============================

* Do not link to the missing copy of a node that was skipped because it can not
  be copied.  When the node had several hard links, copying with
  ``use_hardlinks`` and :program:`ptrepack` stopped at the second one, or
  linked it to another node with the same name in the destination.
* Do not take a soft link for a copy of its target.  When the target had several
  hard links, copying with ``use_hardlinks`` and :program:`ptrepack` could link
  them to a missing or to an unrelated node.
* Fix an :exc:`AttributeError` in :program:`ptrepack` ``--upgrade-flavors`` when
  the leaf to copy is skipped and the source file has a format version older
  than 2.1.
* Preserve shape and dtype when converting arrays to NumPy.  Previously,
  conversion could transpose an :class:`EArray` with a non-leading
  enlargeable dimension or lose the shape of scalar and empty arrays
  (:issue:`660`).
* :meth:`Table.itersequence` no longer stops early when the sequence is longer
  than the table, nor returns wrong rows for coordinates past the end of the
  table, which now raise :exc:`IndexError`.  It also accepts negative
  coordinates.


Changes from 3.11.1 to 3.12.0
=============================

Highlights
----------

* Iterators for ``Tables`` and ``Array*`` objects are now separate objects
  allowing to use multiple (independent) iterators simultaneously.
* It is now possible to configure PyTables to not use ``pickle``.
  This behavior will become the default one starting form the next PyTables
  version.
* Tests has been moved out of the main PyTables packages and are no longer
  installed together with the code.
* A very long list of security fixes and C level sanitization has been
  implemented by several contributors. A huge thank you to all of them.


Improvements
------------

* Add :class:`DateTime64Atom` to store NumPy ``datetime64`` arrays in
  :class:`Array`, :class:`CArray`, :class:`EArray` and :class:`VLArray`
  datasets, without losing the unit, ``NaT`` or any date.  Older versions of
  PyTables read them as 64-bit integers.  Table columns are not supported yet.
  The API is provisional and may change in future versions.  The ``VERSION``
  attribute of new arrays is now 2.5 for :class:`Array`, 1.2 for
  :class:`CArray` and :class:`EArray`, and 1.5 for :class:`VLArray`
  (issue #820).
* Give each :meth:`VLArray.iterrows` iterator its own buffer and row index.
  Use ``rows.nrow`` for explicit iterators. ``array.nrow`` tracks the
  iterator created by ``iter(array)``. Calling ``next(array)`` directly
  and accessing ``VLArray.listarr`` are deprecated.
* Allow repeated indices when reading from an :class:`Array`, :class:`CArray`
  or :class:`EArray` with a list, e.g. ``array[0, [0, 1, 2, 0]]``, like NumPy
  does.  Writing with repeated indices still raises :exc:`IndexError`
  (issue #135).
* Speed up fancy reads and writes on :class:`Array` by selecting regularly
  spaced, increasing index lists with a single HDF5 hyperslab.
* Reduce peak memory in :meth:`Table.read_where` and
  :meth:`Table.get_where_list` by collecting matching row numbers directly
  into a NumPy array.
* Clarify that ``Time64Atom`` and ``Time64Col`` cannot preserve NaN or
  infinity, and document the ``Float64`` alternative (issue #410).
* Honor the Atom default value in :meth:`File.create_array` when creating
  an array with ``atom`` and ``shape`` instead of an explicit object.
  Nonzero defaults and NaN were previously replaced with zeros (issue #423).
* Preserve shaped Atom defaults and non-native byte order when initializing
  CArray and EArray fill values. Nonuniform defaults could previously repeat
  their first element, and foreign-endian defaults could contain incorrect
  data.
* Make column descriptions (:class:`StringCol`, :class:`Int32Col`,
  :class:`EnumCol`, ...) and :class:`Enum` objects picklable and copyable, so
  they can be sent to other processes (issue #340).
* Preserve ``least_significant_digit=0`` when packing and unpacking
  :class:`Filters`; it was previously dropped and read back as ``None``.
* Accept a :class:`numpy.dtype` in :meth:`Atom.from_sctype`, as its type
  hints say; it previously failed with an :exc:`AssertionError`.
* Raise a clear :exc:`ImportError` when ``tables`` is imported by mistake
  from the root of an unbuilt PyTables source checkout, instead of failing
  on the missing ``tables.utilsextension`` module (issue #242).
* Do not fail to import ``tables`` when the Blosc2 library is not found in
  the searched locations but the extensions can load it, e.g. through an
  rpath. "Blosc2 library not found" is now raised only if the extensions
  cannot be loaded.
* Do not keep a node in its parent group when creating it fails, e.g.
  :meth:`File.create_array` with a list of :class:`str`.
  The group could not be listed or walked afterwards, and the name stayed
  taken until the file was reopened.
* Include the HDF5 back trace in the :exc:`HDF5ExtError` raised when a table
  cannot be created, for instance because it has too many columns
  (issue #655).
* Fix indexed queries that could miss rows, for instance an ``|`` with a part
  that matches nothing, when an ``ultralight`` or ``light`` index repeated a
  lookup from its cache (issue #201).
* Fix ``pttree`` on files without any stored data, for instance with only empty
  tables, links or variable length arrays.  It previously failed with a
  :exc:`ZeroDivisionError` or a :exc:`KeyError`.


Breaking changes
----------------

* Full-width, 8-bit HDF5 bitfield arrays now read as ``uint8`` instead of
  ``bool``, preserving values other than zero and one (:issue:`1433`).
  This also affects boolean :class:`Array`, :class:`CArray` and
  :class:`EArray` datasets written by earlier PyTables versions, which
  used full 8-bit precision. Their zero/one values are unchanged; callers
  requiring a boolean dtype can convert the result with ``astype(bool)``.
  Newly written boolean datasets use the documented one-bit precision
  and continue to read as ``bool``.
* The ``tests`` folders have been moved outside the ``tables`` package
  to make it lighter once installed.

  Consequently the ``tables.test`` function is no longer available.

  Moreover, the ``print_versions`` function has been moved to ``tables.utils``.
* The serialization-de-serialization of attributes and datasets via ``pickle``
  now raised a :exc:`PickleSecurityWarning` (see section below).
* Leaves whose raw data is stored in other files (HDF5 external storage, or
  virtual datasets mapped from other files) now open as ``UnImplemented``
  unless the file is opened with ``allow_external_data=True``
  (see section below).
* Unless specifically documented otherwise, now ``start``, ``stop``, ``step``
  parameters of many ``*Array`` and ``Tables`` methods follow the same
  conventions used by the built-in ``slice`` function.


Security fixes
--------------

* Avoid a crash when opening files with invalid UTF-8 HDF5 attribute names.
* Fix writes into a read-only ``out`` buffer in :meth:`Array.read`,
  :meth:`Table.read` and :meth:`Leaf.read_chunk`.  The buffer was checked for
  size and contiguity but not for writeability, and HDF5 fills it through the
  raw pointer exported by the buffer protocol, so one that Python refuses to
  modify was written anyway: a NumPy array from ``np.frombuffer(data)`` or a
  ``memoryview`` over a :class:`bytes` object is read-only, and filling one
  overwrites an immutable object that the rest of the program may share.  A
  read-only buffer is now rejected with a :exc:`ValueError`.
* Fix heap buffer overflow reading a table or an attribute whose on-disk
  compound type carries padding, from a file opened with
  ``allow_padding=False`` (see :data:`parameters.ALLOW_PADDING` and
  ``ptrepack --dont-allow-padding``).  Both readers pass the on-disk type to
  HDF5 as the memory type of the read, while the description repacked the
  record, so every row or element was written into a shorter NumPy container
  and read back as garbage.  A description built from an existing compound
  type now keeps its on-disk layout; the parameter keeps its effect on the
  descriptions built for new datasets.
* Refuse by default to read leaves whose raw data is stored in other files.
  A dataset with HDF5 external storage names raw files holding its data, and
  a virtual dataset maps its data from datasets in other HDF5 files.  HDF5
  opens these files itself when the leaf is read, and their names (absolute
  or relative) are stored in the file being read, so a crafted file could
  make reading one of its leaves return the contents of any local file the
  process can read, with no external link involved.  Such leaves now open as
  ``UnImplemented``, with a warning, unless the file is opened with
  ``allow_external_data=True`` (see :data:`parameters.ALLOW_EXTERNAL_DATA`).
  Virtual datasets whose sources are ordinary datasets of the same file still
  read.
* Fix heap buffer overflow reading a zero-element string system attribute.
  ``H5ATTRget_attribute_string`` sizes its receive buffer with
  ``H5Aget_storage_size``, which is zero for a fixed-length string attribute
  that holds no elements, but the NUL terminator and the returned length still
  used the element size, so the terminator was written past the one-byte
  buffer and the caller read back more bytes than were stored.
  ``is_pytables_file`` reads ``PYTABLES_FORMAT_VERSION`` through this function,
  so merely identifying a crafted file triggered the overflow, as did reading
  a node's ``CLASS`` attribute while opening it.  The terminator and the
  reported length are now kept within the buffer, so such an attribute reads
  as empty.
* Fix out-of-bounds read reading a blosc2 compressed table after
  :meth:`Table.truncate` changed its length.  The optimized read path caches
  the file address of every chunk of the table and indexes it by chunk
  number, and ``truncate()`` was the only operation that changes the number
  of chunks without dropping that cache: growing a table that had already
  been read made the next read index past the cached addresses and use
  whatever followed them as a chunk offset in the file.  Shrinking a table
  and growing it again could also return the removed rows instead of the
  column defaults, since the cache still held the addresses of the chunks
  that were dropped.  ``truncate()`` now discards the chunk address cache
  and the caches for indexed queries, as ``remove_rows()`` does.
* Fix an attribute whose name is reserved for PyTables replacing the state
  of the node's :class:`AttributeSet`.  Attribute names come from the file and
  were cached in the set's own instance dictionary, which is also where it
  keeps ``_v__nodefile``, ``_v__nodepath``, ``_v_attrnames`` and its methods,
  so a file carrying an attribute named ``_v__nodepath`` redirected the reads,
  writes, renames and deletes of that attribute set to the node of its choice:
  setting an attribute on one leaf then modified another node of the file.
  ``check_attribute_name()`` already refuses such names when PyTables writes
  them; they are now kept out of the instance dictionary when read too, and
  stay listed by ``_f_list()`` and readable as ``attrs[name]``.
* Fix out-of-bounds read in :meth:`Table.modify_coordinates` (also reached
  through ``table[coords] = rows``) when ``rows`` holds fewer records than
  there are coordinates.  The guard measured ``len(rows)``, which counts
  bytes for the raw buffer that :meth:`Table.append` accepts and fields for
  a single row, so the update wrote one record per coordinate out of a
  shorter buffer and stored the trailing heap memory in the file (a
  segmentation fault for a large enough selection).  The record count is now
  taken after the conversion to a record array.
* Fix heap buffer overflow in point and fancy selections of an Array,
  CArray or EArray with a multidimensional atom.  The memory dataspace and
  the selected point count were taken from the number of NumPy items in the
  buffer instead of the number of dataset elements, so one selected point
  of an ``Int32Atom((2, 3))`` array asked HDF5 for six points and six
  elements: ``H5Sselect_elements`` read past the coordinates array and
  ``H5Dread`` wrote six elements into a buffer sized for one.  Such
  selections now transfer the right number of elements (fancy selections
  previously failed with a dataspace mismatch).
* Fix heap buffer over-read appending to a VLArray whose ``PSEUDOATOM``
  attribute does not match its stored datatype.  The pseudo-atom
  (``vlstring``, ``vlunicode`` or ``object``) was taken from the file without
  checking its base against the stored atom, so appending to e.g. an int64
  VLArray marked as ``vlstring`` made HDF5 read 8 bytes per byte of the row
  buffer and write the extra heap memory into the file.  Such leaves now open
  as ``UnImplemented``.
* Fix heap buffer overflow reading multidimensional object reference arrays
  with :meth:`Array.read`.  The reference buffer was sized for one element
  per row while HDF5 fills every element of the rows read, so a reference
  array such as a ``(1, 3)`` MATLAB cell array overflowed it.  Reading such
  arrays now returns all of their references.
* Fix out-of-bounds read in indexed queries on a table with more rows than
  its index.  The indexed row iterator read one chunkmap entry per table
  chunk, but the chunkmap is sized after the index, so rows appended and not
  yet added to the index (or a file whose clean index is shorter than its
  table) made it read past the chunkmap and skip arbitrary chunks, returning
  nondeterministic results.  Chunks not covered by the index are now read and
  checked against the condition.
* Fix heap buffer overflow reading a table or compound attribute with a
  member whose name starts with ``_v_``.  ``Description`` takes such names as
  its own settings, so the member was dropped from the NumPy dtype while
  ``H5Dread``/``H5Aread`` still wrote it, overrunning the read buffer.  These
  names are now rejected: such tables open as ``UnImplemented`` and such
  attributes read as unsupported.
* Fix heap buffer overflow reading a variable-length datatype nested in an
  ``H5T_ARRAY`` (or in another vlen).  ``hdf5_to_np_ext_type`` mapped any
  ``H5T_VLEN`` to the atom of its base type, which is only right for the
  top-level vlen of a VLArray, so an array of vlens passed the existing
  top-level checks of the Array and Table readers and was sized from the base
  atom while ``H5Dread`` wrote one ``hvl_t`` per element, overrunning the read
  buffer.  Nested variable-length types are now rejected and such leaves open
  as ``UnImplemented``.
* Honor ``allow_pickle`` for the source file in :func:`copy_file`.  The
  keyword arguments were only used to open the destination, so
  ``copy_file(src, dst, allow_pickle=False)`` still read the source with
  unpickling enabled and a pickled attribute or ``TITLE`` in it was loaded
  (executing arbitrary code) during the copy.  An explicit ``allow_pickle``
  now applies to the source file as well.
* Fix path traversal in ``filenode.read_from_filenode``.  When the target is
  a directory, the output file name is taken from the filenode's
  ``_filename`` attribute, which is stored in the HDF5 file being read, so a
  crafted file could use a name such as ``../x`` or an absolute path to write
  outside that directory.  A stored name that is not a plain file name is
  now rejected with a ``ValueError``.
* Fix path traversal in :class:`ExternalLink` dereferencing.  The linked
  filename is stored in the HDF5 file that contains the link, so a crafted
  file could use a name such as ``../private/secret.h5`` or an absolute path
  to read HDF5 files outside its directory.  The filename is now resolved
  (following symlinks) and a target outside the directory of the file
  containing the link is rejected with a ``ValueError``.  Files that need
  such links can be opened with ``allow_external_data=True``; see
  :data:`parameters.ALLOW_EXTERNAL_DATA`.
* Fix heap buffer overflow reading a single-column compound datatype with
  trailing padding.  ``Description.__init__`` only rebuilt the offset-aware
  NumPy dtype (keeping the on-disk itemsize that carries the padding) when the
  compound had more than one column, so a compound with a single member
  smaller than its ``H5Tget_size`` was repacked and the NumPy container ended
  up smaller than the on-disk element: ``H5Dread``/``H5Aread`` then wrote past
  it for a flat table column, a single-member nested column and an attribute
  alike.  The on-disk itemsize is now kept from one column on.
* Fix heap buffer overflow reading a nested ``H5T_ARRAY`` datatype (an array
  whose base type is itself an array).  ``hdf5_to_np_ext_type`` kept the
  dimensions of the outer array but discarded those of the base, so the NumPy
  container was built smaller than ``H5Tget_size`` while ``H5Dread`` and
  ``H5Aread`` wrote the full element, overrunning the buffer for an Array
  leaf, a nested-array table column and an attribute alike.  The base
  dimensions are now carried through, so the value reads back with its full
  shape.
* Fix crash reading a table whose compound type has an integer column with no
  matching native size (3, 5, 6 or 7 bytes).  ``get_nested_type`` builds the
  native in-memory compound sized from the on-disk type and inserts each
  member at its on-disk offset, which only holds while every member keeps its
  on-disk size.  An odd-precision integer has no NumPy counterpart, so
  ``get_native_type`` widens it and the inserted member overruns the compound;
  ``H5Dread`` then walks past the malformed datatype on read (crash in
  ``H5T__sort_value``).  Such a column is now rejected and the leaf opens as
  ``UnImplemented``.
* Fix heap buffer overflow and wild pointer dereference reading a leaf whose
  ``CLASS`` attribute disagrees with its datatype.  A ``CLASS`` attribute
  selects the reader without re-checking the datatype, so a foreign file could
  point the VLArray reader at a fixed ``H5T_ARRAY`` dataset (read as an array
  of ``hvl_t`` handles, overflowing the row buffer and dereferencing
  file-controlled bytes as pointers) or the Array/CArray/EArray readers at a
  variable-length dataset (``hvl_t`` handles written into a buffer sized for
  the base atom).  ``H5VLARRAYget_info`` now requires an ``H5T_VLEN`` datatype
  and ``Array._open_array`` rejects ``H5T_VLEN``, so the leaf opens as
  ``UnImplemented`` instead.
* Build wheels against HDF5 2.2.0; fix blosc2 filter buffer size.

  The HDF5 1.14.6 bundled in PyTables v3.11.1 wheels was affected by ~30
  published CVEs whose fixes shipped only on the HDF5 2.x line
  (see HDFGroup/cve_hdf5), including CVE-2025-44905 and CVE-2025-44904
  (both rated 8.8 HIGH by NVD) and the CVE-2026-17572/17573/17574 batch
  fixed in 2.2.0.
* Fix heap buffer overflow reading Blosc2 datasets whose filter typesize
  disagrees with the datatype.  ``get_blosc2_slice`` took the element size
  from the Blosc2 filter metadata (``cd_values[2]``) instead of the
  dataset's datatype, so a crafted file could make the optimized slice read
  copy past the receive buffer.  The optimized path now falls back to the
  plain HDF5 read when the two sizes disagree.
* Fix heap buffer overflow reading tables with a variable-length column.
  ``get_nested_type`` mapped a variable-length compound member to its base
  atom and dropped the on-disk ``hvl_t`` size, so the NumPy record was
  smaller than the on-disk row while ``H5Dread`` filled the whole ``hvl_t``,
  writing past the read buffer.  Such a column is now rejected and the leaf
  opens as ``UnImplemented``.
* Fix out-of-bounds write opening a ``Table`` or ``VLArray`` leaf whose
  dataset has more than one dimension.  ``Table._get_info`` and
  ``H5VLARRAYget_info`` read the dataset extent into a single ``hsize_t``
  (both are 1-D entities), so a chunked compound or vlen dataset of higher
  rank made ``H5Sget_simple_extent_dims`` write past that buffer, reachable
  from a forged ``CLASS`` attribute.  Both readers now reject a rank other
  than one and the leaf opens as ``UnImplemented``.
* Keep ``allow_pickle=False`` when dereferencing an :class:`ExternalLink`.
  The linked file was opened with the default policy, so a file opened with
  unpickling disabled could still have pickles loaded from a second file it
  links to.  The linked file now inherits the disabled policy unless
  ``allow_pickle`` is passed explicitly to the link call.
* Fix temporary file hijacking while optimizing an index.
  ``Index.create_temp`` used ``tempfile.mkstemp`` only to pick a name, closed
  the descriptor and reopened the same path through HDF5, so another local
  user with write access to ``tmp_dir`` (by default the directory of the file
  holding the table) could swap the name for a symbolic link between the two
  steps and have the index temporaries truncate and overwrite any file the
  process can write.  The temporary file is now created inside a private
  directory of its own, which also keeps the column values it holds
  unreadable by other users.
* Fix out-of-bounds read and write through a row iterator that has not read
  any row yet.  :meth:`Table.iterrows`, :meth:`Table.where` and
  :meth:`Table.itersequence` return the :class:`Row` object itself, and its
  buffer position stays at the ``-1`` sentinel until the first iteration
  step, so reading a field, assigning to one or calling
  :meth:`Row.update` before advancing the iterator addressed the record
  before the read buffer: the assignment wrote a field-sized value there and
  ``update()`` copied that record into the file.  These three now raise a
  :exc:`RuntimeError`, as :meth:`Row.fetch_all_fields` already did.
* Do not use plain eval in PyTables utilities (fixes security issues
  GHSA-54cf-28h8-9p23_ and GHSA-6mmx-p77c-4hmr_).
* Fix NULL-pointer dereference when opening a malformed HDF5 root attribute
  (Closes GHSA-jc4m-9v2h-9348_).
* Pickle payloads can execute arbitrary code while they are loaded.

  Untrusted files can now be opened with
  ``open_file(..., allow_pickle=False)``.

  The :data:`parameters.ALLOW_PICKLE` parameter controls the default for
  files opened without an explicit ``allow_pickle`` argument; set it to
  ``False`` to disable unpickling globally for new file handles.

  The same per-file opt-out can be passed through pandas_ as
  ``pandas.read_hdf(..., allow_pickle=False)`` or
  ``pandas.HDFStore(..., allow_pickle=False)``.

  Writing remains enabled and emits :exc:`PickleSecurityWarning`, since the
  resulting data requires unpickling to be read.
  The :program:`ptdump` and :program:`ptrepack` utilities keep unpickling
  disabled unless ``--allow-pickle`` is given, and :program:`pttree` never
  unpickles.

  Automatic unpickling remains enabled by default for compatibility.

  The default is expected to change to disabled in PyTables 3.13.

  See also GHSA-3r7g-mq96-7hhc_.


Deprecations
------------

* The ``__next__`` method and the ``listarr`` attribute of the ``Table`` and
  ``Array`` objects is now deprecated. Such methods/attributes will be removed
  in the next PyTables version.
* The use of ``pickle`` in PyTables is considered unsafe and is now deprecated.
  There is no concrete plan to remove it for the time being but, starting from
  the next version, PyTables will not use ``pickle`` by default.
  The possibility to opt-in will be kept for the time being for backward
  compatibility.


Bugs fixed
----------

* Fix ``ptrepack --non-recursive`` with tables in subgroups, which ended with
  a :exc:`NoSuchNodeError` after the copy.
* Fix ``ptdump --range`` with negative values or with a stop past the last
  row. The range is now applied like a Python slice.
* ``pttree`` accepts an array, table or link as the node to display, instead
  of raising :exc:`AttributeError`.
* Fix sorting of ``float16`` columns in indexes, which compared the bit
  patterns of the values: indexed queries could return no rows, and sorted
  reads were out of order if there were negative values. Existing indexes on
  such columns have to be rebuilt with :meth:`Column.reindex`.
* Preserve boolean grouping in compound indexed table queries. Nested
  conjunctions and disjunctions could omit matching rows, including when
  only some conditions were indexable (:issue:`564`).
* Queries on a column with a ``light`` index no longer miss rows that were
  appended after the index was created.  Existing index files do not need
  to be rebuilt.
* File nodes count the size of a buffer in bytes, not items, in ``write()``
  and ``readinto()``.  Writing a buffer with multi-byte items (e.g. an
  ``array.array("H")`` or a 16-bit NumPy array) stored only part of the data.
* File nodes return an empty bytes object for ``readline(0)``, instead of a
  whole line, and accept ``readline(None)``, like the :mod:`io` module.
* ``truncate()`` on a file node no longer moves the current position to the
  new size, like the :mod:`io` module.
* Read full-width 8-, 16-, 32- and 64-bit HDF5 bitfield arrays as unsigned
  integers, preserving their width and byte order. One-bit precision
  bitfields still map to booleans, and wider bitfields with custom
  precision or offsets remain unsupported (:issue:`1433`).
* Give :class:`Array`, :class:`CArray` and :class:`EArray` independent row
  iterators, so nested and interleaved iteration does not share a cursor
  or read buffer (:issue:`293`).
* Normalize ``Table``'s ``expectedrows`` to a Python integer, as for
  ``EArray`` and ``VLArray``, so large NumPy integer estimates do not
  overflow when calculating the chunk size (gh-961).
* :meth:`Table.read_sorted`, :meth:`Index.read_sorted`,
  :meth:`Index.read_indices` and index slicing now treat a negative *start*
  or *stop*, or one past the end, like a slice.  Before, they returned extra
  or no rows, or raised ``OverflowError``.  A *start* without *stop* and
  *step* still selects a single row.
* The same methods, and :meth:`Table.copy` with *sortby*, now also treat
  *start* and *stop* like a slice when *step* is negative.  Before, they
  counted from the end (:issue:`1481`).
* Preserve input array flavor conversion after expression evaluation fails
  or an expression iterator is suspended or closed.  Existing conversion
  settings are restored after each input buffer is evaluated.
* Read fixed-size, non-chunked variable-length numeric datasets as
  :class:`VLArray` objects (:issue:`1111`). Preserve the row count when HDF5
  rejects a resize beyond the dataset's storage limits.
* ``copy()`` of a string, complex or enumerated column description (e.g.
  ``StringCol(5).copy()``) no longer raises ``TypeError``, and copies of
  columns keep their ``attrs``.
* Point selections preserve coordinate views and accept read-only index arrays.
* Atom shapes reject non-integer dimensions instead of silently truncating
  them.
* Copies of soft and external links, e.g. in a recursive copy of a group, are
  listed in their new group.  They were missing until the file was reopened,
  and a copy of the new group lost them.  Copying a link to another group
  without a new name no longer raises ``TypeError``.
* Array indexing rejects out-of-range and non-integer indices before converting
  coordinates or accessing data.
* ``SoftLink.is_dangling()`` returns ``True`` for a dangling link.  It raised
  ``NoSuchNodeError``.
* Reusing an :class:`Expr` after selecting an input range or a smaller output
  no longer truncates later results.  Evaluation and iteration preserve the
  expression's input shape, so ranges can also be reset between calls.
* Columns named like a Numexpr function (e.g. ``where`` or ``abs``) can be
  used in :meth:`Table.where` and the other query methods.  They were taken
  for the function, so the query failed (:issue:`638`).
* Reading a table whose on-disk compound type has a nested compound column
  with padding no longer overflows the read buffer.  The description now
  keeps the on-disk itemsize and member offsets of nested columns (as it
  already did for the top-level type, see #765), so the NumPy container
  matches ``H5Tget_size`` and ``H5Dread`` cannot write past it.
* ``indexesextension.keysort`` now rejects a second array shorter than the
  first instead of reordering it out of bounds.  It reorders the first
  ``len(array1)`` elements of ``array2`` in place, so a shorter ``array2``
  was read and written past its end.
* Indexed queries now reject an index whose ``bounds`` or ``ranges``
  arrays do not match the dtype (and, for ``ranges``, the shape) of its
  ``sorted`` values.  The search buffers are sized after ``sorted``, so a
  wider ``bounds`` array in a crafted file made ``H5Dread`` write past them.
* Indexed queries now reject last row reads that do not fit their
  destination buffer.  ``sortedLR`` was read in chunks of ``chunksize //
  reduction`` elements (both index attributes) into a buffer holding one
  ``sorted`` chunk, and ``indicesLR`` with its own type into a buffer sized
  for the ``indices`` itemsize, so a crafted file could make ``H5Dread``
  write past either buffer.
* Opening a leaf or attribute whose datatype is an enum with a base integer
  wider than 8 bytes no longer overflows a heap buffer.  ``get_native_type``
  and ``get_type_enum`` asked HDF5 for the native type with
  ``H5Tget_native_type``, which overruns its buffer for such a base; the
  width is now checked first and the type is treated as unsupported.
* Group and node walks, including ``ptdump``, terminate when group hard links
  form cycles (:issue:`794`). Links to an ancestor are listed without
  traversing their children again; non-cyclic aliases retain their descendants.
* Preserve pending :meth:`Row.update` changes when iteration stops early.
  :meth:`Table.flush`, :meth:`File.flush` and :meth:`File.close` now write
  them even if the iterator has been discarded (:issue:`8`, :issue:`1098`).
* :meth:`Table.where` (and hence :meth:`Table.read_where`,
  :meth:`Table.get_where_list` and :meth:`Table.append_where`) now treats a
  *start* with no *stop* like a Python slice, i.e. the rows from *start* to
  the last one are considered.  Previously only one row was considered
  (:issue:`797`).
* :meth:`Leaf.copy` (and hence :meth:`Group._f_copy_children`,
  :meth:`File.copy_file` and ``ptrepack --range``) now treats a *start* with
  no *stop* like a Python slice, i.e. the rows from *start* to the last one are
  copied.  Previously only one row was copied.  This includes
  :meth:`Table.copy` with *sortby*.
* Preserve field values when :meth:`Table.append` converts structured arrays
  with a different dtype or byteorder (:issue:`658`), and copy strided arrays
  before appending their records.
* Do the same for structured arrays passed to :meth:`Table.modify_rows` and
  :meth:`Table.modify_coordinates`, or assigned to table rows.
  :meth:`Table.modify_column` and :meth:`Table.modify_columns` now preserve
  the values of structured arrays with a non-native byteorder (:issue:`658`).
* :meth:`Table.append` no longer overwrites the :class:`Time64Col` values of
  a structured array that matches the table's dtype.
* Fix :meth:`Table.remove_rows` with a *step* greater than 1, which removed
  the wrong rows or raised ``OverflowError``.  An empty range now removes
  nothing instead of raising ``HDF5ExtError``, and :meth:`Table.remove_row`
  accepts negative indices.
* Indexing a multidimensional :class:`Array` with a single list or 1-D
  array of integers, e.g. ``array[[0, 2]]``, now selects along the first
  axis like NumPy instead of raising ``HDF5ExtError``.
* Modifying a nested column of an indexed table (with :meth:`Row.update`,
  :meth:`Table.modify_column` or :meth:`Table.modify_columns`) no longer
  raises ``KeyError``, and indexes on its subcolumns are marked dirty
  (:issue:`699`).
* Setting a table row from a record scalar, e.g. ``table[2] = table[0]``,
  no longer raises ``ValueError``.
* Queries that compare an indexed column with another column, e.g.
  ``table.where("a > b")`` or ``table.where("a == a")``, no longer raise
  ``AttributeError: 'Column' object has no attribute 'tolist'``.  The index
  of such a column is not used for that comparison.
* Queries on an indexed integer column no longer raise ``OverflowError`` for
  infinite limits like ``col < inf``, for limits outside of the 64-bit range,
  and for limits outside of the column range like ``col >= -1`` on a
  :class:`UInt32Col`.
* Fix :meth:`Table.read_sorted`, :meth:`Index.read_indices` and
  :meth:`Index.read_sorted` returning only one row when both *start* and
  *step* were given without *stop*.  Passing *start* alone still selects
  a single row.
* :meth:`Table.iterrows` and :meth:`Table.read` with a negative *step* now
  return the same rows as the equivalent Python slice.  Before, they could
  raise ``OverflowError``, skip the last row or (for :meth:`Table.read`)
  return wrong or uninitialized values.
* :meth:`Table.append` accepts a single row given as a tuple or a record
  (e.g. ``table.append(table[0])``) instead of raising ``IndexError``, and
  :meth:`Table.modify_rows` accepts a single record.
* The error raised by :meth:`EArray.append` for an object of the wrong rank
  now shows the rank of the EArray instead of ``(myrank)``.
* :meth:`VLArray.get_row_size` accepts negative row numbers, counting from
  the end like indexing does, instead of raising ``OverflowError``.
* Fix issue with non-zero direct-chunk filter mask (:issue:`1325`).
* Fix infinite busy loop in ``ObjectCache.updateslot`` (:issue:`1254`).
* Fix ``VLArray.append`` after ``truncate()`` writing past the new extent
  and reading back empty values (:issue:`1102`).
* Fix a one byte stack buffer overflow when opening a dataset whose HDF5
  datatype has a byte order PyTables does not support, i.e. VAX ordered or
  mixed endian types.
* Fix a heap buffer overflow when reading a compound (record) attribute whose
  HDF5 datatype carries trailing padding; the read buffer now keeps the
  on-disk itemsize, matching how padded tables are already handled.
* Fix an out of bounds stack read when opening a dataset whose filter
  pipeline holds more client data values than ``get_filter_names()`` reads
  at once; the count HDF5 reports is now clamped to the buffer it filled.
  Filter client data values above ``0x7fffffff`` are also no longer reported
  as negative numbers on platforms where ``long`` is 32 bit, i.e. Windows.
* Fix a heap buffer overflow when reading an ``H5T_BITFIELD`` attribute or
  dataset wider than one byte.  PyTables mapped every bitfield to the 1-byte
  ``bool`` dtype, so the read buffer was sized below the on-disk type and
  ``H5Aread``/``H5Dread`` wrote past it.  Only 1-byte bitfields (booleans)
  are produced by PyTables, so wider ones from foreign files are now
  reported as an unsupported type instead.
* Fix a heap buffer overflow when reading a string system attribute that
  holds more than one element.  ``H5ATTRget_attribute_string`` sized its
  buffer for a single element, but ``H5Aread`` fills the whole attribute,
  so a non-scalar string attribute wrote past it.  ``is_pytables_file``
  reads ``PYTABLES_FORMAT_VERSION`` through that path, so merely
  identifying a foreign file could trigger the overflow; the buffer is now
  sized for the whole attribute.
* Slices combined with a list of indices, e.g. ``array[[0, 1], 1:-1]``, now
  accept a negative stop with a positive start, and bounds past the ends of
  the axis, instead of raising ``IndexError``.
* Fix typos in docstrings, comments and error messages.
* Indexed queries no longer miss infinite values in ``float32`` columns, empty
  strings with ``<`` and ``<=``, or integers with a negative fractional limit
  (e.g. the zeros in ``col > -0.5``).  String limits ending in a byte that is
  not ASCII no longer raise :exc:`UnicodeEncodeError`.
* Queries on an indexed float column no longer miss rows because of NaNs.
  These are sorted last in every slice of the index, and a full slice that
  ends in a NaN was left out almost completely.
* Negated comparisons on indexed columns, e.g. ``~(col == 0)``, no longer
  return wrong rows or raise ``KeyError`` or ``TypeError``.  Negated ``==``
  on non-boolean columns and negated comparisons with floating point values
  now scan the table.
* Assigning to an empty slice of an array whose start is past its stop, e.g.
  ``array[3:1] = 0``, no longer crashes or raises :exc:`HDF5ExtError`.
* Accept a boolean mask on one axis of an :class:`Array`, :class:`CArray` or
  :class:`EArray`, e.g. ``array[mask, :]`` or ``array[:, mask]``, for reading
  and writing.  An array raised :exc:`TypeError`, and a list of booleans was
  taken as the indices 0 and 1 (issue #310).
* Indexed queries that repeat a condition with a variable that now stands for
  another column, e.g. ``table.where("x < 5", {"x": column})`` for several
  columns, no longer return the rows of the first query.  The same applies to
  equal values of different types, e.g. ``float32`` and ``float64``.
* Accept a list of records read from a table, e.g. ``[table[0], table[1]]``, in
  :meth:`Table.append`, :meth:`Table.modify_rows`,
  :meth:`Table.modify_coordinates` and when assigning to table rows.  It
  raised :exc:`ValueError` (issue #19).


Other changes
-------------

* Minimum Python_ version is now 3.11.
* Minimum Cython_ version is now v3.2.
* Minimum numpy_ version is nor 2.0.
* Add git submodule for hdf5-blosc2 v3.0.1.
* Fix compatibility with c-blosc2 v3.x
* Read scalar HDF5 enum attributes as NumPy scalars with the corresponding
  integer dtype, including enum attributes stored with a foreign byte order.
* Move test data to a dedicated sub-folder to ``tests``.
* Add Windows ARM64 wheels builds.
* Fix compatibility with numpy_ >= 2.5.
* Update the vendored c-blosc to v1.21.7.


Thanks to:

* Teddy Tennant
* Jacob Rideout
* Adrian Altenhoff
* Max (maxtaran2010)
* YuuLuo
* Raashish Aggarwal
* Naveed
* CAOShurong
* Eric Larson
* Nikhil Dabas
* Lim Jooyoung
* Jeff
* Jay (jay23606)


.. _Python: https://www.python.org
.. _Cython: https://cython.org
.. _numpy: https://numpy.org
.. _pandas: https://pandas.pydata.org
.. _GHSA-54cf-28h8-9p23:
    https://github.com/PyTables/PyTables/security/advisories/GHSA-54cf-28h8-9p23
.. _GHSA-6mmx-p77c-4hmr:
    https://github.com/PyTables/PyTables/security/advisories/GHSA-6mmx-p77c-4hmr
.. _GHSA-jc4m-9v2h-9348:
    https://github.com/PyTables/PyTables/security/advisories/GHSA-jc4m-9v2h-9348
.. _GHSA-3r7g-mq96-7hhc:
    https://github.com/PyTables/PyTables/security/advisories/GHSA-3r7g-mq96-7hhc
