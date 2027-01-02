import numpy as np
import pytest

import tables


@pytest.mark.parametrize("kind", ["array", "table"])
def test_caller_byteorder(tmp_path, kind):
    values = [16, 33, 307]
    if kind == "array":
        data = np.array(values, dtype="<i4")
    else:
        data = np.array([(x,) for x in values], dtype=[("value", "<i4")])
    original = data.copy()
    original_bytes = data.tobytes()
    original_dtype = data.dtype
    with tables.open_file(tmp_path / "test.h5", "w") as f:
        create = f.create_array if kind == "array" else f.create_table
        big = create("/", "big", data, byteorder="big")[:]
        little = create("/", "little", data, byteorder="little")[:]
    np.testing.assert_array_equal(big, original)
    np.testing.assert_array_equal(little, original)
    assert data.tobytes() == original_bytes
    assert data.dtype == original_dtype
