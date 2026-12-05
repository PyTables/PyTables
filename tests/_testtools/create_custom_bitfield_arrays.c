/* Create custom_bitfield_arrays.h5 for test_hdf5compat.
 *
 * h5cc -o create_custom_bitfield_arrays create_custom_bitfield_arrays.c
 * ./create_custom_bitfield_arrays OUTPUT.h5
 */
#include <hdf5.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr) do { if ((expr) < 0) { \
    fprintf(stderr, "%s failed\n", #expr); exit(1); } } while (0)

int main(int argc, char **argv)
{
    hid_t file, space, types[2];
    const char *orders[] = {"le", "be"};
    hsize_t dims[] = {2};
    uint16_t values[] = {1, 255};
    char name[64];

    if (argc != 2) {
        fprintf(stderr, "usage: %s OUTPUT.h5\n", argv[0]);
        return 1;
    }
    file = H5Fcreate(argv[1], H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    CHECK(file);
    space = H5Screate_simple(1, dims, NULL);
    CHECK(space);
    types[0] = H5T_STD_B16LE;
    types[1] = H5T_STD_B16BE;
    for (int endian = 0; endian < 2; endian++) {
        for (int offset = 0; offset <= 4; offset += 4) {
            hid_t type = H5Tcopy(types[endian]);
            CHECK(type);
            CHECK(H5Tset_precision(type, 8));
            CHECK(H5Tset_offset(type, offset));
            snprintf(name, sizeof(name), "precision8_offset%d_%s",
                     offset, orders[endian]);
            hid_t dataset = H5Dcreate2(file, name, type, space,
                                      H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            CHECK(dataset);
            CHECK(H5Dwrite(dataset, H5T_NATIVE_B16, H5S_ALL, H5S_ALL,
                           H5P_DEFAULT, values));
            CHECK(H5Dclose(dataset));
            CHECK(H5Tclose(type));
        }
    }
    CHECK(H5Sclose(space));
    CHECK(H5Fclose(file));
    return 0;
}
