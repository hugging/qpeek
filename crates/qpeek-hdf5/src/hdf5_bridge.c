/*
 * HDF5 static C bridge for qpeek:
 * 1. Built-in Zstandard filter (ID 32015), supporting both single-frame and streaming/multi-frame
 *    Zstd chunks as well as arbitrary external `cd_values` headers.
 * 2. Custom Windows full-share read-only VFD (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`)
 *    with HDF5 metadata accumulation & data sieving enabled (eliminates WinError 32 against atomic
 *    `os.replace` writers and coalesces small SMB B-tree reads), plus an in-memory zero-copy VFD for `.h5.zst`.
 * 3. 32 MiB Raw Data Chunk Cache configuration (`H5Pset_cache`) and 2D multi-column union hyperslab
 *    reads (`H5S_SELECT_OR`) so compressed chunks are decompressed at most once across K columns.
 */

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "hdf5.h"
#include "H5FDdevelop.h"
#include "zstd.h"

#define QPEEK_ZSTD_FILTER_ID 32015
#define QPEEK_MAX_ADDR (((haddr_t)1 << (8 * sizeof(haddr_t) - 1)) - 1)
#define QPEEK_MAX_ZSTD_CHUNK_BYTES (256ULL * 1024ULL * 1024ULL)

/* ============================================================================
 * 1. Zstandard Filter (ID 32015) with Streaming Fallback
 * ============================================================================ */

static size_t
qpeek_zstd_decompress_streaming(const void *src, size_t src_len, void **out_buf, size_t *out_cap)
{
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    if (dctx == NULL)
        return 0;

    size_t cap = (src_len <= (size_t)(QPEEK_MAX_ZSTD_CHUNK_BYTES / 4))
                     ? (src_len * 4)
                     : (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES;
    if (cap < 65536)
        cap = 65536;
    if (cap > (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES)
        cap = (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES;

    void *dst = H5allocate_memory(cap, 0);
    if (dst == NULL) {
        ZSTD_freeDCtx(dctx);
        return 0;
    }

    ZSTD_inBuffer in_b = { src, src_len, 0 };
    size_t written = 0;
    size_t ret = 0;

    while (in_b.pos < in_b.size) {
        if (written == cap) {
            if (cap >= (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES) {
                H5free_memory(dst);
                ZSTD_freeDCtx(dctx);
                return 0;
            }
            size_t new_cap = (cap > (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES / 2)
                                 ? (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES
                                 : (cap * 2);
            void *grown = H5resize_memory(dst, new_cap);
            if (grown == NULL) {
                H5free_memory(dst);
                ZSTD_freeDCtx(dctx);
                return 0;
            }
            dst = grown;
            cap = new_cap;
        }
        ZSTD_outBuffer out_b = { (uint8_t *)dst + written, cap - written, 0 };
        ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
        if (ZSTD_isError(ret)) {
            H5free_memory(dst);
            ZSTD_freeDCtx(dctx);
            return 0;
        }
        written += out_b.pos;
    }

    /* Drain any remaining buffered bytes in current frame */
    while (ret > 0) {
        if (written == cap) {
            if (cap >= (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES) {
                H5free_memory(dst);
                ZSTD_freeDCtx(dctx);
                return 0;
            }
            size_t new_cap = (cap > (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES / 2)
                                 ? (size_t)QPEEK_MAX_ZSTD_CHUNK_BYTES
                                 : (cap * 2);
            void *grown = H5resize_memory(dst, new_cap);
            if (grown == NULL) {
                H5free_memory(dst);
                ZSTD_freeDCtx(dctx);
                return 0;
            }
            dst = grown;
            cap = new_cap;
        }
        ZSTD_outBuffer out_b = { (uint8_t *)dst + written, cap - written, 0 };
        ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
        if (ZSTD_isError(ret) || out_b.pos == 0) {
            H5free_memory(dst);
            ZSTD_freeDCtx(dctx);
            return 0;
        }
        written += out_b.pos;
    }

    ZSTD_freeDCtx(dctx);
    if (written == 0 || ret != 0) {
        H5free_memory(dst);
        return 0;
    }
    *out_buf = dst;
    *out_cap = cap;
    return written;
}

static size_t
qpeek_zstd_filter(unsigned int flags, size_t cd_nelmts,
                  const unsigned int cd_values[], size_t nbytes,
                  size_t *buf_size, void **buf)
{
    void *output = NULL;
    size_t output_size = 0;
    size_t result = 0;

    if (flags & H5Z_FLAG_REVERSE) {
        (void)cd_nelmts;
        (void)cd_values;

        unsigned long long frame_size = ZSTD_getFrameContentSize(*buf, nbytes);
        if (frame_size == ZSTD_CONTENTSIZE_ERROR)
            return 0;

        size_t first_frame_csize = ZSTD_findFrameCompressedSize(*buf, nbytes);
        if (ZSTD_isError(first_frame_csize))
            return 0;

        /* Route unknown-size or multi-frame chunks directly to streaming decompressor */
        if (frame_size == ZSTD_CONTENTSIZE_UNKNOWN || first_frame_csize < nbytes) {
            result = qpeek_zstd_decompress_streaming(*buf, nbytes, &output, &output_size);
            if (result == 0)
                return 0;
        } else {
            if (frame_size == 0 || frame_size > QPEEK_MAX_ZSTD_CHUNK_BYTES || frame_size > SIZE_MAX)
                return 0;
            output_size = (size_t)frame_size;
            output = H5allocate_memory(output_size, 0);
            if (output == NULL)
                return 0;
            result = ZSTD_decompress(output, output_size, *buf, nbytes);
            if (ZSTD_isError(result)) {
                H5free_memory(output);
                return 0;
            }
        }
    } else {
        if (cd_nelmts > 1)
            return 0;
        int level = (cd_nelmts >= 1) ? (int)cd_values[0] : 3;
        output_size = ZSTD_compressBound(nbytes);
        output = H5allocate_memory(output_size, 0);
        if (output == NULL)
            return 0;
        result = ZSTD_compress(output, output_size, *buf, nbytes, level);
        if (ZSTD_isError(result)) {
            H5free_memory(output);
            return 0;
        }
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

/* ============================================================================
 * 2. Windows Full-Share Read-Only VFD (`FILE_SHARE_READ | WRITE | DELETE`)
 * ============================================================================ */

#ifdef _WIN32

typedef struct QpeekWin32RoFile {
    H5FD_t pub;
    HANDLE handle;
    haddr_t eoa;
    haddr_t eof;
    int has_file_id;
    DWORD vol_serial;
    DWORD idx_high;
    DWORD idx_low;
} QpeekWin32RoFile;

static hid_t g_qpeek_win32_ro_vfd_id = H5I_INVALID_HID;

static H5FD_t *
qpeek_win32_ro_open(const char *name, unsigned flags, hid_t fapl_id, haddr_t maxaddr)
{
    (void)fapl_id;
    if (name == NULL || *name == '\0')
        return NULL;
    /* Strictly read-only driver */
    if ((flags & H5F_ACC_RDWR) || (flags & H5F_ACC_CREAT) || (flags & H5F_ACC_TRUNC))
        return NULL;

    int wlen = MultiByteToWideChar(CP_UTF8, 0, name, -1, NULL, 0);
    if (wlen <= 0)
        return NULL;
    wchar_t *wpath = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (wpath == NULL)
        return NULL;
    if (MultiByteToWideChar(CP_UTF8, 0, name, -1, wpath, wlen) <= 0) {
        free(wpath);
        return NULL;
    }

    /* Support long Windows paths (>= 248 chars) via extended-length `\\?\` / `\\?\UNC\` prefix */
    wchar_t *open_path = wpath;
    wchar_t *ext_path = NULL;
    size_t chars = (size_t)(wlen - 1);
    if (chars >= 248
        && !(chars >= 4 && wpath[0] == L'\\' && wpath[1] == L'\\'
             && (wpath[2] == L'?' || wpath[2] == L'.') && wpath[3] == L'\\')) {
        if (chars >= 2 && (wpath[0] == L'\\' || wpath[0] == L'/')
            && (wpath[1] == L'\\' || wpath[1] == L'/')) {
            size_t ext_len = 8 + (chars - 2) + 1;
            ext_path = (wchar_t *)malloc(ext_len * sizeof(wchar_t));
            if (ext_path != NULL) {
                memcpy(ext_path, L"\\\\?\\UNC\\", 8 * sizeof(wchar_t));
                for (size_t i = 2; i <= chars; i++) {
                    ext_path[8 + i - 2] = (wpath[i] == L'/') ? L'\\' : wpath[i];
                }
                open_path = ext_path;
            }
        } else if (chars >= 3 && wpath[1] == L':' && (wpath[2] == L'\\' || wpath[2] == L'/')) {
            size_t ext_len = 4 + chars + 1;
            ext_path = (wchar_t *)malloc(ext_len * sizeof(wchar_t));
            if (ext_path != NULL) {
                memcpy(ext_path, L"\\\\?\\", 4 * sizeof(wchar_t));
                for (size_t i = 0; i <= chars; i++) {
                    ext_path[4 + i] = (wpath[i] == L'/') ? L'\\' : wpath[i];
                }
                open_path = ext_path;
            }
        }
    }

    HANDLE h = CreateFileW(
        open_path,
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        NULL);
    free(ext_path);
    free(wpath);

    if (h == INVALID_HANDLE_VALUE)
        return NULL;

    LARGE_INTEGER fsize;
    if (!GetFileSizeEx(h, &fsize) || fsize.QuadPart < 0) {
        CloseHandle(h);
        return NULL;
    }

    QpeekWin32RoFile *f = (QpeekWin32RoFile *)calloc(1, sizeof(QpeekWin32RoFile));
    if (f == NULL) {
        CloseHandle(h);
        return NULL;
    }

    BY_HANDLE_FILE_INFORMATION info;
    if (GetFileInformationByHandle(h, &info)) {
        f->has_file_id = 1;
        f->vol_serial = info.dwVolumeSerialNumber;
        f->idx_high = info.nFileIndexHigh;
        f->idx_low = info.nFileIndexLow;
    }

    f->handle = h;
    f->eof = (haddr_t)fsize.QuadPart;
    f->eoa = 0;
    f->pub.maxaddr = maxaddr;
    return (H5FD_t *)f;
}

static herr_t
qpeek_win32_ro_close(H5FD_t *_file)
{
    QpeekWin32RoFile *f = (QpeekWin32RoFile *)_file;
    if (f == NULL)
        return 0;
    if (f->handle != INVALID_HANDLE_VALUE && f->handle != NULL) {
        CloseHandle(f->handle);
        f->handle = INVALID_HANDLE_VALUE;
    }
    free(f);
    return 0;
}

static int
qpeek_win32_ro_cmp(const H5FD_t *_f1, const H5FD_t *_f2)
{
    const QpeekWin32RoFile *f1 = (const QpeekWin32RoFile *)_f1;
    const QpeekWin32RoFile *f2 = (const QpeekWin32RoFile *)_f2;
    if (f1->has_file_id && f2->has_file_id) {
        if (f1->vol_serial < f2->vol_serial) return -1;
        if (f1->vol_serial > f2->vol_serial) return 1;
        if (f1->idx_high < f2->idx_high) return -1;
        if (f1->idx_high > f2->idx_high) return 1;
        if (f1->idx_low < f2->idx_low) return -1;
        if (f1->idx_low > f2->idx_low) return 1;
        return 0;
    }
    return (f1 < f2) ? -1 : ((f1 > f2) ? 1 : 0);
}

static herr_t
qpeek_win32_ro_query(const H5FD_t *_f, unsigned long *flags)
{
    (void)_f;
    if (flags) {
        *flags = H5FD_FEAT_ACCUMULATE_METADATA_READ | H5FD_FEAT_DATA_SIEVE;
    }
    return 0;
}

static haddr_t
qpeek_win32_ro_get_eoa(const H5FD_t *_file, H5FD_mem_t type)
{
    (void)type;
    const QpeekWin32RoFile *f = (const QpeekWin32RoFile *)_file;
    return f->eoa;
}

static herr_t
qpeek_win32_ro_set_eoa(H5FD_t *_file, H5FD_mem_t type, haddr_t addr)
{
    (void)type;
    QpeekWin32RoFile *f = (QpeekWin32RoFile *)_file;
    f->eoa = addr;
    return 0;
}

static haddr_t
qpeek_win32_ro_get_eof(const H5FD_t *_file, H5FD_mem_t type)
{
    (void)type;
    const QpeekWin32RoFile *f = (const QpeekWin32RoFile *)_file;
    return f->eof;
}

static herr_t
qpeek_win32_ro_read(H5FD_t *_file, H5FD_mem_t type, hid_t dxpl_id,
                    haddr_t addr, size_t size, void *buf)
{
    (void)type;
    (void)dxpl_id;
    QpeekWin32RoFile *f = (QpeekWin32RoFile *)_file;
    if (addr == HADDR_UNDEF || (size > 0 && (uint64_t)addr > UINT64_MAX - (uint64_t)size))
        return -1;
    uint8_t *dst = (uint8_t *)buf;
    uint64_t cur_off = (uint64_t)addr;
    size_t rem = size;

    while (rem > 0) {
        DWORD chunk = (rem > 0x40000000ULL) ? 0x40000000U : (DWORD)rem;
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.Offset = (DWORD)(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(cur_off >> 32);

        DWORD got = 0;
        BOOL ok = ReadFile(f->handle, dst, chunk, &got, &ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF) {
                got = 0;
            } else {
                return -1;
            }
        }
        if (got == 0) {
            /* HDF5 VFD contract: zero-fill any read extending past physical EOF */
            memset(dst, 0, rem);
            break;
        }
        dst += got;
        cur_off += got;
        rem -= got;
    }
    return 0;
}

static herr_t
qpeek_win32_ro_write_unsupported(H5FD_t *_file, H5FD_mem_t type, hid_t dxpl_id,
                                 haddr_t addr, size_t size, const void *buf)
{
    (void)_file; (void)type; (void)dxpl_id; (void)addr; (void)size; (void)buf;
    return -1;
}

static const H5FD_class_t g_qpeek_win32_ro_class = {
    H5FD_CLASS_VERSION,
    (H5FD_class_value_t)(H5_VFD_RESERVED + 77),
    "qpeek_win32_ro",
    QPEEK_MAX_ADDR,
    H5F_CLOSE_STRONG,
    NULL,                        /* terminate */
    NULL,                        /* sb_size */
    NULL,                        /* sb_encode */
    NULL,                        /* sb_decode */
    0,                           /* fapl_size */
    NULL,                        /* fapl_get */
    NULL,                        /* fapl_copy */
    NULL,                        /* fapl_free */
    0,                           /* dxpl_size */
    NULL,                        /* dxpl_copy */
    NULL,                        /* dxpl_free */
    qpeek_win32_ro_open,         /* open */
    qpeek_win32_ro_close,        /* close */
    qpeek_win32_ro_cmp,          /* cmp */
    qpeek_win32_ro_query,        /* query */
    NULL,                        /* get_type_map */
    NULL,                        /* alloc */
    NULL,                        /* free */
    qpeek_win32_ro_get_eoa,      /* get_eoa */
    qpeek_win32_ro_set_eoa,      /* set_eoa */
    qpeek_win32_ro_get_eof,      /* get_eof */
    NULL,                        /* get_handle */
    qpeek_win32_ro_read,         /* read */
    qpeek_win32_ro_write_unsupported, /* write */
    NULL,                        /* read_vector */
    NULL,                        /* write_vector */
    NULL,                        /* read_selection */
    NULL,                        /* write_selection */
    NULL,                        /* flush */
    NULL,                        /* truncate */
    NULL,                        /* lock (NULL so HDF5 never rejects writer-held v3 superblock files) */
    NULL,                        /* unlock */
    NULL,                        /* del */
    NULL,                        /* ctl */
    H5FD_FLMAP_DICHOTOMY
};

#endif /* _WIN32 */

/* ============================================================================
 * 3. Zero-Copy Read-Only Memory VFD (`qpeek_mem_ro`, for `.h5.zst` buffers)
 * ============================================================================ */

typedef struct QpeekMemFapl {
    const uint8_t *ptr;
    size_t len;
} QpeekMemFapl;

typedef struct QpeekMemRoFile {
    H5FD_t pub;
    const uint8_t *ptr;
    size_t len;
    haddr_t eoa;
} QpeekMemRoFile;

static hid_t g_qpeek_mem_ro_vfd_id = H5I_INVALID_HID;

static void *
qpeek_mem_fapl_copy(const void *_old)
{
    if (_old == NULL)
        return NULL;
    QpeekMemFapl *copy = (QpeekMemFapl *)malloc(sizeof(QpeekMemFapl));
    if (copy != NULL)
        memcpy(copy, _old, sizeof(QpeekMemFapl));
    return copy;
}

static herr_t
qpeek_mem_fapl_free(void *_fapl)
{
    free(_fapl);
    return 0;
}

static H5FD_t *
qpeek_mem_ro_open(const char *name, unsigned flags, hid_t fapl_id, haddr_t maxaddr)
{
    (void)name;
    if ((flags & H5F_ACC_RDWR) || (flags & H5F_ACC_CREAT) || (flags & H5F_ACC_TRUNC))
        return NULL;
    const QpeekMemFapl *fapl = (const QpeekMemFapl *)H5Pget_driver_info(fapl_id);
    if (fapl == NULL || fapl->ptr == NULL)
        return NULL;

    QpeekMemRoFile *f = (QpeekMemRoFile *)calloc(1, sizeof(QpeekMemRoFile));
    if (f == NULL)
        return NULL;
    f->ptr = fapl->ptr;
    f->len = fapl->len;
    f->eoa = 0;
    f->pub.maxaddr = maxaddr;
    return (H5FD_t *)f;
}

static herr_t
qpeek_mem_ro_close(H5FD_t *_file)
{
    free(_file);
    return 0;
}

static int
qpeek_mem_ro_cmp(const H5FD_t *_f1, const H5FD_t *_f2)
{
    const QpeekMemRoFile *f1 = (const QpeekMemRoFile *)_f1;
    const QpeekMemRoFile *f2 = (const QpeekMemRoFile *)_f2;
    if (f1->ptr < f2->ptr) return -1;
    if (f1->ptr > f2->ptr) return 1;
    if (f1->len < f2->len) return -1;
    if (f1->len > f2->len) return 1;
    return 0;
}

static haddr_t
qpeek_mem_ro_get_eoa(const H5FD_t *_file, H5FD_mem_t type)
{
    (void)type;
    return ((const QpeekMemRoFile *)_file)->eoa;
}

static herr_t
qpeek_mem_ro_set_eoa(H5FD_t *_file, H5FD_mem_t type, haddr_t addr)
{
    (void)type;
    ((QpeekMemRoFile *)_file)->eoa = addr;
    return 0;
}

static haddr_t
qpeek_mem_ro_get_eof(const H5FD_t *_file, H5FD_mem_t type)
{
    (void)type;
    return (haddr_t)((const QpeekMemRoFile *)_file)->len;
}

static herr_t
qpeek_mem_ro_read(H5FD_t *_file, H5FD_mem_t type, hid_t dxpl_id,
                  haddr_t addr, size_t size, void *buf)
{
    (void)type;
    (void)dxpl_id;
    const QpeekMemRoFile *f = (const QpeekMemRoFile *)_file;
    if (addr == HADDR_UNDEF || addr > (haddr_t)SIZE_MAX)
        return -1;
    size_t off = (size_t)addr;
    if (off >= f->len) {
        memset(buf, 0, size);
        return 0;
    }
    size_t avail = f->len - off;
    size_t n = (size <= avail) ? size : avail;
    memcpy(buf, f->ptr + off, n);
    if (n < size)
        memset((uint8_t *)buf + n, 0, size - n);
    return 0;
}

static herr_t
qpeek_mem_ro_write_unsupported(H5FD_t *_file, H5FD_mem_t type, hid_t dxpl_id,
                               haddr_t addr, size_t size, const void *buf)
{
    (void)_file; (void)type; (void)dxpl_id; (void)addr; (void)size; (void)buf;
    return -1;
}

static const H5FD_class_t g_qpeek_mem_ro_class = {
    H5FD_CLASS_VERSION,
    (H5FD_class_value_t)(H5_VFD_RESERVED + 78),
    "qpeek_mem_ro",
    QPEEK_MAX_ADDR,
    H5F_CLOSE_STRONG,
    NULL, NULL, NULL, NULL,
    sizeof(QpeekMemFapl),
    NULL,
    qpeek_mem_fapl_copy,
    qpeek_mem_fapl_free,
    0, NULL, NULL,
    qpeek_mem_ro_open,
    qpeek_mem_ro_close,
    qpeek_mem_ro_cmp,
    NULL, NULL, NULL, NULL,
    qpeek_mem_ro_get_eoa,
    qpeek_mem_ro_set_eoa,
    qpeek_mem_ro_get_eof,
    NULL,
    qpeek_mem_ro_read,
    qpeek_mem_ro_write_unsupported,
    NULL, NULL, NULL, NULL, NULL, NULL,
    NULL,
    NULL,
    NULL, NULL,
    H5FD_FLMAP_DICHOTOMY
};

int
qpeek_register_hdf5_vfds(void)
{
#ifdef _WIN32
    if (g_qpeek_win32_ro_vfd_id < 0) {
        g_qpeek_win32_ro_vfd_id = H5FDregister(&g_qpeek_win32_ro_class);
        if (g_qpeek_win32_ro_vfd_id < 0)
            return -1;
    }
#endif
    if (g_qpeek_mem_ro_vfd_id < 0) {
        g_qpeek_mem_ro_vfd_id = H5FDregister(&g_qpeek_mem_ro_class);
        if (g_qpeek_mem_ro_vfd_id < 0)
            return -1;
    }
    return 0;
}

int
qpeek_h5p_configure_readonly_fapl(hid_t fapl_id)
{
#if H5_VERSION_GE(1, 10, 7)
    if (H5Pset_file_locking(fapl_id, 0, 1) < 0)
        return -1;
#endif
    /* Upgrade Raw Data Chunk Cache from default 1 MiB to 32 MiB / 1021 slots so multi-MB
     * compressed chunks never thrash during multi-column reads or streaming chart scans. */
    (void)H5Pset_cache(fapl_id, 0, 1021, 32 * 1024 * 1024, 0.75);
    /* Enable 256 KiB metadata block read accumulation & data sieving for SMB efficiency */
    (void)H5Pset_sieve_buf_size(fapl_id, 256 * 1024);

#ifdef _WIN32
    if (g_qpeek_win32_ro_vfd_id >= 0) {
        if (H5Pset_driver(fapl_id, g_qpeek_win32_ro_vfd_id, NULL) < 0)
            return -1;
    }
#endif
    return 0;
}

int
qpeek_h5p_configure_memory_fapl(hid_t fapl_id, const uint8_t *ptr, size_t len)
{
    if (ptr == NULL || len == 0 || g_qpeek_mem_ro_vfd_id < 0)
        return -1;
#if H5_VERSION_GE(1, 10, 7)
    (void)H5Pset_file_locking(fapl_id, 0, 1);
#endif
    (void)H5Pset_cache(fapl_id, 0, 1021, 32 * 1024 * 1024, 0.75);

    QpeekMemFapl info;
    info.ptr = ptr;
    info.len = len;
    return H5Pset_driver(fapl_id, g_qpeek_mem_ro_vfd_id, &info) < 0 ? -1 : 0;
}

int
qpeek_zstd_decompress_stream_c(const uint8_t *src, size_t src_len, size_t max_out,
                               uint8_t **out_ptr, size_t *out_len)
{
    if (src == NULL || out_ptr == NULL || out_len == NULL)
        return -1;
    if (max_out == 0)
        return -2;
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    if (dctx == NULL)
        return -1;

    size_t cap = (src_len <= max_out / 3) ? (src_len * 3) : max_out;
    if (cap < 65536)
        cap = (max_out < 65536) ? max_out : 65536;
    if (cap > max_out)
        cap = max_out;

    uint8_t *dst = (uint8_t *)malloc(cap > 0 ? cap : 1);
    if (dst == NULL) {
        ZSTD_freeDCtx(dctx);
        return -1;
    }

    ZSTD_inBuffer in_b = { src, src_len, 0 };
    size_t written = 0;
    size_t ret = 0;
    while (in_b.pos < in_b.size) {
        if (written == cap) {
            if (cap >= max_out) {
                free(dst);
                ZSTD_freeDCtx(dctx);
                return -2;
            }
            size_t next_cap = (cap > max_out / 2) ? max_out : cap * 2;
            uint8_t *grown = (uint8_t *)realloc(dst, next_cap);
            if (grown == NULL) {
                free(dst);
                ZSTD_freeDCtx(dctx);
                return -1;
            }
            dst = grown;
            cap = next_cap;
        }
        ZSTD_outBuffer out_b = { dst + written, cap - written, 0 };
        ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
        if (ZSTD_isError(ret)) {
            free(dst);
            ZSTD_freeDCtx(dctx);
            return -1;
        }
        written += out_b.pos;
    }

    /* Drain any buffered output remaining inside ZSTD_DCtx after input reached EOF */
    while (ret > 0) {
        if (written == cap) {
            if (cap >= max_out) {
                free(dst);
                ZSTD_freeDCtx(dctx);
                return -2;
            }
            size_t next_cap = (cap > max_out / 2) ? max_out : cap * 2;
            uint8_t *grown = (uint8_t *)realloc(dst, next_cap);
            if (grown == NULL) {
                free(dst);
                ZSTD_freeDCtx(dctx);
                return -1;
            }
            dst = grown;
            cap = next_cap;
        }
        ZSTD_outBuffer out_b = { dst + written, cap - written, 0 };
        ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
        if (ZSTD_isError(ret) || out_b.pos == 0) {
            free(dst);
            ZSTD_freeDCtx(dctx);
            return -1;
        }
        written += out_b.pos;
    }

    ZSTD_freeDCtx(dctx);
    if (src_len > 0 && ret != 0) {
        free(dst);
        return -1;
    }
    *out_ptr = dst;
    *out_len = written;
    return 0;
}

void
qpeek_free_c_buf(void *p)
{
    free(p);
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

static herr_t
qpeek_block_elink_cb(const char *parent_file_name,
                     const char *parent_group_name,
                     const char *child_file_name,
                     const char *child_object_name,
                     unsigned *acc_flags,
                     hid_t fapl_id,
                     void *op_data)
{
    (void)parent_file_name;
    (void)parent_group_name;
    (void)child_file_name;
    (void)child_object_name;
    (void)acc_flags;
    (void)fapl_id;
    (void)op_data;
    return -1;
}

int
qpeek_h5o_get_token(hid_t obj_id, uint8_t out_token[16])
{
    H5O_info2_t oinfo;
    memset(out_token, 0, 16);
    if (H5Oget_info3(obj_id, &oinfo, H5O_INFO_BASIC) < 0)
        return -1;
    memcpy(out_token, &oinfo.token, sizeof(oinfo.token) <= 16 ? sizeof(oinfo.token) : 16);
    return 0;
}

/*
 * Inspects a link inside `group_id` without opening external files or traversing soft-link cycles:
 * returns link type (`0 = hard`, `1 = soft`, `2 = external/ud`, `< 0 = error`) and fills
 * `obj_type` (`0 = group`, `1 = dataset`, `2 = other`, `-1 = dangling/blocked`) and `obj_token`
 * (16-byte `H5O_token_t`) for cycle detection.
 */
int
qpeek_h5l_classify_member(hid_t group_id, const char *name, int *out_link_type,
                          int *out_obj_type, uint8_t out_token[16])
{
    H5L_info2_t linfo;
    if (H5Lget_info2(group_id, name, &linfo, H5P_DEFAULT) < 0)
        return -1;

    if (linfo.type == H5L_TYPE_EXTERNAL || linfo.type >= H5L_TYPE_UD_MIN) {
        *out_link_type = 2;
        *out_obj_type = 2;
        memset(out_token, 0, 16);
        return 0;
    }
    *out_link_type = (linfo.type == H5L_TYPE_SOFT) ? 1 : 0;

    hid_t lapl = H5P_DEFAULT;
    if (linfo.type == H5L_TYPE_SOFT) {
        lapl = H5Pcreate(H5P_LINK_ACCESS);
        if (lapl < 0)
            return -1;
        /* Prevent a soft link whose target traverses an external link from opening another file */
        if (H5Pset_elink_cb(lapl, qpeek_block_elink_cb, NULL) < 0) {
            H5Pclose(lapl);
            return -1;
        }
    }

    H5O_info2_t oinfo;
    herr_t o_rc = H5Oget_info_by_name3(group_id, name, &oinfo, H5O_INFO_BASIC, lapl);
    if (lapl != H5P_DEFAULT)
        H5Pclose(lapl);

    if (o_rc < 0) {
        *out_obj_type = -1;
        memset(out_token, 0, 16);
        return 0;
    }

    memset(out_token, 0, 16);
    memcpy(out_token, &oinfo.token, sizeof(oinfo.token) <= 16 ? sizeof(oinfo.token) : 16);
    if (oinfo.type == H5O_TYPE_GROUP)
        *out_obj_type = 0;
    else if (oinfo.type == H5O_TYPE_DATASET)
        *out_obj_type = 1;
    else
        *out_obj_type = 2;
    return 0;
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

    hsize_t h_start[32];
    hsize_t h_count[32];
    if (ndims > 32) {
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
 * Reads K sorted distinct columns (`sorted_cols[0..num_cols]`) across `[row_offset, row_offset + row_count)`
 * of a 2D dataset in ONE single `H5Dread` call via `H5S_SELECT_OR` union hyperslabs.
 * Each underlying compressed HDF5 chunk is visited and decompressed AT MOST ONCE!
 */
int
qpeek_h5d_read_cols_2d(hid_t ds_id,
                       hid_t mem_type_id,
                       uint64_t row_offset,
                       uint64_t row_count,
                       int num_cols,
                       const uint64_t *sorted_cols,
                       void *buf)
{
    if (row_count == 0 || num_cols <= 0)
        return 0;

    hid_t file_space = H5Dget_space(ds_id);
    if (file_space < 0)
        return -1;

    for (int k = 0; k < num_cols; k++) {
        hsize_t h_start[2] = { (hsize_t)row_offset, (hsize_t)sorted_cols[k] };
        hsize_t h_count[2] = { (hsize_t)row_count, 1 };
        H5S_seloper_t op = (k == 0) ? H5S_SELECT_SET : H5S_SELECT_OR;
        if (H5Sselect_hyperslab(file_space, op, h_start, NULL, h_count, NULL) < 0) {
            H5Sclose(file_space);
            return -1;
        }
    }

    hsize_t total_elems = (hsize_t)row_count * (hsize_t)num_cols;
    hid_t mem_space = H5Screate_simple(1, &total_elems, NULL);
    if (mem_space < 0) {
        H5Sclose(file_space);
        return -1;
    }

    herr_t status = H5Dread(ds_id, mem_type_id, mem_space, file_space, H5P_DEFAULT, buf);
    H5Sclose(mem_space);
    H5Sclose(file_space);
    return status < 0 ? -1 : 0;
}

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

int
qpeek_h5t_reclaim_attr_vlen(hid_t mem_type_id, hid_t space_id, void *buf)
{
    if (buf == NULL)
        return 0;
    return H5Treclaim(mem_type_id, space_id, H5P_DEFAULT, buf) < 0 ? -1 : 0;
}

int
qpeek_h5p_set_zstd(hid_t dcpl_id, unsigned int level)
{
    unsigned int cd_values[1];
    cd_values[0] = level;
    return H5Pset_filter(dcpl_id, QPEEK_ZSTD_FILTER_ID, H5Z_FLAG_MANDATORY, 1, cd_values) < 0 ? -1 : 0;
}
