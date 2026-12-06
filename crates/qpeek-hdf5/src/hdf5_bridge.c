/*
 * HDF5 static C bridge for qpeek:
 * 1. Built-in Zstandard filter (ID 32015), adapted from netCDF-C H5Zzstd.c (BSD-3-Clause)
 *    and aligned 1:1 with DanielHauge/h5v.
 * 2. Explicit H5Pset_file_locking(fapl, 0, 1) wrapper for Windows lock-free read access.
 * 3. Runtime version, filter availability, hyperslab H5Dread, and vlen reclaim helpers.
 */

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "hdf5.h"
#include "zstd.h"

#define QPEEK_ZSTD_FILTER_ID 32015

static size_t
qpeek_zstd_filter(unsigned int flags, size_t cd_nelmts,
                  const unsigned int cd_values[], size_t nbytes,
                  size_t *buf_size, void **buf)
{
    void *output;
    size_t output_size;
    size_t result;

    if (cd_nelmts > 1)
        return 0;

    if (flags & H5Z_FLAG_REVERSE) {
        unsigned long long frame_size = ZSTD_getFrameContentSize(*buf, nbytes);

        if (frame_size == ZSTD_CONTENTSIZE_ERROR ||
            frame_size == ZSTD_CONTENTSIZE_UNKNOWN || frame_size > SIZE_MAX)
            return 0;
        output_size = (size_t)frame_size;
        output = H5allocate_memory(output_size, 0);
        if (output == NULL)
            return 0;
        result = ZSTD_decompress(output, output_size, *buf, nbytes);
    } else {
        int level = (cd_nelmts >= 1) ? (int)cd_values[0] : 3;
        output_size = ZSTD_compressBound(nbytes);
        output = H5allocate_memory(output_size, 0);
        if (output == NULL)
            return 0;
        result = ZSTD_compress(output, output_size, *buf, nbytes, level);
    }

    if (ZSTD_isError(result)) {
        H5free_memory(output);
        return 0;
    }

    H5free_memory(*buf);
    *buf = output;
    *buf_size = output_size;
    return result;
}

static const H5Z_class2_t qpeek_zstd_filter_class = {
    H5Z_CLASS_T_VERS,
    QPEEK_ZSTD_FILTER_ID,
    1,
    1,
    "Zstandard",
    NULL,
    NULL,
    qpeek_zstd_filter,
};

int
qpeek_register_hdf5_zstd_filter(void)
{
    return H5Zregister(&qpeek_zstd_filter_class) < 0 ? -1 : 0;
}

int
qpeek_h5p_disable_file_locking(hid_t fapl_id)
{
#if H5_VERSION_GE(1, 10, 7)
    /* use_file_locking = 0 (FALSE), ignore_when_disabled = 1 (TRUE) */
    return H5Pset_file_locking(fapl_id, 0, 1) < 0 ? -1 : 0;
#else
    (void)fapl_id;
    return 0;
#endif
}

int
qpeek_hdf5_libversion(unsigned int *majnum, unsigned int *minnum, unsigned int *relnum)
{
    return H5get_libversion(majnum, minnum, relnum) < 0 ? -1 : 0;
}

int
qpeek_hdf5_filter_avail(int filter_id)
{
    htri_t avail = H5Zfilter_avail((H5Z_filter_t)filter_id);
    return avail > 0 ? 1 : 0;
}

/*
 * Reads a contiguous hyperslab (or scalar when ndims == 0) into a caller-allocated
 * flat native memory buffer `buf` with `total_elems` elements of `mem_type_id`.
 */
int
qpeek_h5d_read_hyperslab(hid_t ds_id,
                         hid_t mem_type_id,
                         int ndims,
                         const uint64_t *start,
                         const uint64_t *count,
                         uint64_t total_elems,
                         void *buf)
{
    if (ndims <= 0) {
        return H5Dread(ds_id, mem_type_id, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) < 0 ? -1 : 0;
    }

    if (total_elems == 0) {
        return 0;
    }

    hid_t file_space = H5Dget_space(ds_id);
    if (file_space < 0) {
        return -1;
    }

    hsize_t h_start[16];
    hsize_t h_count[16];
    if (ndims > 16) {
        H5Sclose(file_space);
        return -1;
    }
    for (int i = 0; i < ndims; i++) {
        h_start[i] = (hsize_t)start[i];
        h_count[i] = (hsize_t)count[i];
    }

    if (H5Sselect_hyperslab(file_space, H5S_SELECT_SET, h_start, NULL, h_count, NULL) < 0) {
        H5Sclose(file_space);
        return -1;
    }

    hsize_t mem_dim = (hsize_t)total_elems;
    hid_t mem_space = H5Screate_simple(1, &mem_dim, NULL);
    if (mem_space < 0) {
        H5Sclose(file_space);
        return -1;
    }

    herr_t status = H5Dread(ds_id, mem_type_id, mem_space, file_space, H5P_DEFAULT, buf);
    H5Sclose(mem_space);
    H5Sclose(file_space);
    return status < 0 ? -1 : 0;
}

/*
 * Reclaims heap buffers allocated by libhdf5 for variable-length strings / vlen arrays
 * inside a flat 1D buffer of `total_elems` items of `mem_type_id`.
 */
int
qpeek_h5t_reclaim_vlen(hid_t mem_type_id, uint64_t total_elems, void *buf)
{
    if (total_elems == 0 || buf == NULL) {
        return 0;
    }
    hsize_t mem_dim = (hsize_t)total_elems;
    hid_t mem_space = H5Screate_simple(1, &mem_dim, NULL);
    if (mem_space < 0) {
        return -1;
    }
    herr_t status = H5Treclaim(mem_type_id, mem_space, H5P_DEFAULT, buf);
    H5Sclose(mem_space);
    return status < 0 ? -1 : 0;
}

/*
 * Applies a Zstandard filter (ID 32015) on a Dataset Creation Property List (used in tests
 * and tools to verify built-in Zstd round-trip compression/decompression).
 */
int
qpeek_h5p_set_zstd(hid_t dcpl_id, unsigned int level)
{
    unsigned int cd_values[1];
    cd_values[0] = level;
    return H5Pset_filter(dcpl_id, QPEEK_ZSTD_FILTER_ID, H5Z_FLAG_MANDATORY, 1, cd_values) < 0 ? -1 : 0;
}
