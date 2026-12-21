================================
Using your own custom data types
================================

A :class:`tables.IsDescription` defines the columns in a table. If you also
want table-specific methods, subclass :class:`tables.Table` and give the
subclass a unique ``_c_classid``. PyTables stores this identifier in the
table's ``CLASS`` attribute and uses it to select the class when reopening
the table. The class definition must have been imported in the process
reading the file; the Python code is not stored in the file.

For example, the following subclass adds a method for reading a column.
Create the table with the subclass constructor, not with
:meth:`tables.File.create_table`, which creates an ordinary table::

    import numpy as np
    import tables as tb

    class MeasurementTable(tb.Table):
        _c_classid = "MEASUREMENT_TABLE"

        def read_values(self):
            return self.read(field="value")

    data = np.array([(5.0,), (7.0,)], dtype=[("value", "f8")])
    with tb.open_file("measurements.h5", "w") as h5file:
        measurements = MeasurementTable(h5file.root, "readings", data)
        np.testing.assert_array_equal(measurements.read_values(), [5.0, 7.0])

    with tb.open_file("measurements.h5") as h5file:
        measurements = h5file.root.readings
        assert isinstance(measurements, MeasurementTable)
        np.testing.assert_array_equal(measurements.read_values(), [5.0, 7.0])

Based on the original recipe submitted by Kevin R. Thornton.
