#include "llama-ple-disk.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#if !defined(__wasi__)
#include <sys/mman.h>
#if defined(__linux__)
#include <sys/stat.h>
#endif
#endif

static void * ple_map_anon(size_t len) {
#if defined(__wasi__)
    GGML_UNUSED(len);
    errno = ENOTSUP;
    return nullptr;
#else
    void * m = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
#endif
}

static void ple_unmap(void * p, size_t len) {
#if defined(__wasi__)
    GGML_UNUSED(p);
    GGML_UNUSED(len);
#else
    munmap(p, len);
#endif
}
#endif

struct llama_ple_disk::impl {
    std::string fname;
    int         fd     = -1;
    bool        direct = false;
    size_t      offs   = 0;
    ggml_type   type   = GGML_TYPE_COUNT;
    int64_t     ne0    = 0;
    int64_t     nrows  = 0;
    int64_t     n_out  = 0;     // floats per gathered row
    bool        coded  = false; // rows are decoded by the gather's row_decoder, not by to_float
    size_t      rs     = 0;     // bytes per row
    size_t      block  = 4096;  // O_DIRECT alignment for offset, length and buffer
    ggml_to_float_t to_float = nullptr;

    // direct-mapped cache of raw rows: slot = row & mask, tag = row
    size_t               n_slots = 0;
    size_t               mask    = 0;
    std::vector<int64_t> tags;
    std::vector<uint8_t> slab;

    // per-gather scratch, reused
    std::vector<std::pair<int32_t, uint32_t>>  order;    // (row, position in idx) sorted by row: equal rows are adjacent
    std::vector<uint32_t>                      runs;     // order[runs[u]..runs[u+1]) are the positions of distinct row u
    std::vector<uint8_t>                       raw;      // [distinct rows, rs]
    std::vector<std::pair<int32_t, uint32_t>>  misses;   // (row, index into raw)
    float *                                    dst     = nullptr; // destination of the gather in progress
    const row_decoder *                        decode  = nullptr; // row decoder of the gather in progress, if coded
    const uint8_t *                            src_full = nullptr; // preloaded table while a gather reads from it
    uint8_t *                                  bounce0 = nullptr; // calling-thread bounce buffer

    std::mutex mtx; // one gather at a time; a model is shared by every context built on it

    // worker pool, started on first use; a job is n_items items handed out `grain` at a time
    enum class job_kind { read, dequant };
    job_kind                 job       = job_kind::read;
    size_t                   n_items   = 0;
    size_t                   grain     = 1;
    int32_t                  n_threads = 1;
    std::vector<std::thread> workers;
    std::mutex               pm;
    std::condition_variable  cv_work;
    std::condition_variable  cv_done;
    uint64_t                 gen     = 0;
    size_t                   pending = 0;
    std::atomic<size_t>      next{0};
    bool                     stop    = false;

    // LLAMA_PLE_PRELOAD=1: the whole table is read once into anonymous (huge-page) RAM by background threads; once
    // complete, gathers dequantize straight from it (no syscalls, no cold reads)
    uint8_t *           full_map   = nullptr;   // mmap base (page aligned, covers the aligned span of the table)
    size_t              full_len   = 0;
    const uint8_t *     full_rows  = nullptr;   // row 0 of the table inside full_map
    std::atomic<bool>   full_ready{false};
    std::thread         full_loader;

    bool                   file_map_pending = false;
    const uint8_t *        file_rows = nullptr;
    void *                 file_map = nullptr;
    size_t                 file_len = 0;
    uint64_t               st_mapped = 0;

    uint64_t st_calls = 0, st_rows = 0, st_uniq = 0, st_hits = 0, st_reads = 0, st_bytes = 0;
    double   st_ms = 0;

    impl(const std::string & fname, size_t offs, ggml_type type, int64_t ne0, int64_t nrows, const params & p)
        : fname(fname), offs(offs), type(type), ne0(ne0), nrows(nrows) {
#if defined(_WIN32)
        throw std::runtime_error("llama_ple_disk: not supported on Windows");
#else
        if (ggml_is_quantized(type) && ne0 % ggml_blck_size(type) != 0) {
            throw std::runtime_error(format("llama_ple_disk: row of %lld %s elements is not a whole number of blocks",
                                            (long long) ne0, ggml_type_name(type)));
        }
        rs    = ggml_row_size(type, ne0);
        coded = p.ne_out > 0;
        n_out = coded ? p.ne_out : ne0;
        if (!coded && type != GGML_TYPE_F32) {
            to_float = ggml_get_type_traits(type)->to_float;
            if (to_float == nullptr) {
                throw std::runtime_error(format("llama_ple_disk: no dequantizer for %s", ggml_type_name(type)));
            }
        }

        direct = p.direct_io;
        if (direct) {
            // only Linux has O_DIRECT; Darwin turns the page cache off per descriptor
            // with F_NOCACHE after the open
#if defined(O_DIRECT)
            fd = open(fname.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
#else
            fd = open(fname.c_str(), O_RDONLY | O_CLOEXEC);
#if defined(F_NOCACHE)
            if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) < 0) {
                LLAMA_LOG_WARN("%s: F_NOCACHE on %s failed (%s); reads go through the page cache\n",
                               __func__, fname.c_str(), strerror(errno));
                direct = false;
            }
#else
            direct = false;
#endif
#endif
            if (fd < 0) {
                LLAMA_LOG_WARN("%s: direct open of %s failed (%s); falling back to buffered reads\n",
                               __func__, fname.c_str(), strerror(errno));
                direct = false;
            }
        }
        if (fd < 0) {
            fd = open(fname.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                throw std::runtime_error(format("llama_ple_disk: failed to open %s: %s", fname.c_str(), strerror(errno)));
            }
        }

        n_threads = std::max<int32_t>(1, p.n_threads);
        if (const char * e = getenv("LLAMA_PLE_THREADS")) {
            n_threads = std::max(1, atoi(e));
        }

        if (getenv("LLAMA_PLE_PRELOAD") && atoi(getenv("LLAMA_PLE_PRELOAD")) != 0) {
            start_preload();
        } else {
#if defined(__linux__)
            // IQ4_NL's dequantizer reads aligned half scales.
            file_map_pending = p.buffered_map && !p.direct_io && !direct && !coded && type == GGML_TYPE_IQ4_NL &&
                    offs % alignof(uint16_t) == 0 && rs % alignof(uint16_t) == 0;
#endif
        }
        if (p.cache_bytes >= rs) {
            size_t n = p.cache_bytes / rs;
            n_slots = 1;
            while (n_slots * 2 <= n) {
                n_slots *= 2;
            }
            mask = n_slots - 1;
            tags.assign(n_slots, -1);
            slab.resize(n_slots * rs);
        }
#endif
    }

    ~impl() {
#if !defined(_WIN32)
        if (full_loader.joinable()) {
            full_loader.join();
        }
        if (full_map) {
            ple_unmap(full_map, full_len);
        }
        {
            std::lock_guard<std::mutex> lk(pm);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & w : workers) {
            w.join();
        }
        if (file_map) {
            ple_unmap(file_map, file_len);
        }
        free(bounce0);
        if (fd >= 0) {
            close(fd);
        }
#endif
    }

#if !defined(_WIN32)
    void try_file_map() {
        file_map_pending = false;
#if defined(__linux__)
        const long page = sysconf(_SC_PAGESIZE);
        struct stat st{};
        if (page <= 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
                (uint64_t) st.st_size > SIZE_MAX || offs > (size_t) st.st_size || rs == 0 ||
                nrows <= 0 || (uint64_t) nrows > ((size_t) st.st_size - offs) / rs) {
            return;
        }

        const size_t head = offs % (size_t) page;
        const size_t len = head + (size_t) nrows * rs;
        void * m = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, (off_t) (offs - head));
        if (m == MAP_FAILED) {
            return;
        }
        madvise(m, len, MADV_RANDOM);
        file_map = m;
        file_len = len;
        file_rows = (const uint8_t *) m + head;
#endif
    }

    void start_preload() {
        const size_t pg   = 4096;
        const off_t  a0   = (off_t) offs & ~(off_t) (pg - 1);
        const size_t need = (size_t) ((off_t) offs - a0) + (size_t) nrows * rs;
        full_len = ((need + (2u << 20) - 1) / (2u << 20)) * (2u << 20);
        void * m = ple_map_anon(full_len);
        if (m == nullptr) {
            LLAMA_LOG_WARN("llama_ple_disk: preload mmap of %zu bytes failed (%s)\n", full_len, strerror(errno));
            full_len = 0;
            return;
        }
        full_map = (uint8_t *) m;
#if defined(MADV_HUGEPAGE)
        madvise(full_map, full_len, MADV_HUGEPAGE);   // 2 MiB pages: 27 GB of 4 KiB pages would fragment the GTT pool
#endif
        full_rows = full_map + ((off_t) offs - a0);
        const std::string path = fname;
        full_loader = std::thread([this, path, a0, need]() {
            const auto t0 = std::chrono::steady_clock::now();
            int dfd = -1;
#if defined(O_DIRECT)
            dfd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);   // keeps the 27 GB out of the page cache
#endif
            const bool dio = dfd >= 0;
            if (!dio) {
                dfd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            }
            if (dfd < 0) {
                LLAMA_LOG_WARN("llama_ple_disk: preload open failed (%s)\n", strerror(errno));
                return;
            }
            const size_t chunk = 64u << 20;
            const size_t n_chunks = (need + chunk - 1) / chunk;
            std::atomic<size_t> next_chunk{0};
            std::atomic<bool>   failed{false};
            auto reader = [&]() {
                for (;;) {
                    const size_t c = next_chunk.fetch_add(1);
                    if (c >= n_chunks || failed) {
                        break;
                    }
                    size_t len = std::min(chunk, need - c * chunk);
                    if (dio) {
                        len = ((len + 4095) / 4096) * 4096;
                    }
                    size_t got = 0;
                    while (got < len) {
                        const ssize_t r = pread(dfd, full_map + c * chunk + got, len - got, a0 + (off_t) (c * chunk + got));
                        if (r < 0 && errno == EINTR) {
                            continue;
                        }
                        if (r <= 0) {
                            break;
                        }
                        got += (size_t) r;
                    }
                    if (got < std::min(chunk, need - c * chunk)) {
                        failed = true;
                    }
                }
            };
            std::vector<std::thread> rt;
            for (int t = 0; t < 8; ++t) {
                rt.emplace_back(reader);
            }
            for (auto & t : rt) {
                t.join();
            }
            close(dfd);
            if (failed) {
                LLAMA_LOG_WARN("llama_ple_disk: preload of %s failed, staying on pread\n", path.c_str());
                return;
            }
            full_ready = true;
            LLAMA_LOG_INFO("llama_ple_disk: preloaded %.2f GiB in %.1f s (%s)\n", need / (1024.0 * 1024.0 * 1024.0),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), dio ? "direct" : "buffered");
            if (getenv("LLAMA_PLE_STATS")) {
                fprintf(stderr, "ple_preload: done %.2f GiB in %.1f s\n", need / (1024.0 * 1024.0 * 1024.0),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
        });
    }

    size_t bounce_size() const {
        return ((rs + block - 1) / block) * block + 2 * block;
    }

    uint8_t * alloc_bounce() const {
        void * ptr = nullptr;
        if (posix_memalign(&ptr, block, bounce_size()) != 0) {
            throw std::runtime_error("llama_ple_disk: posix_memalign failed");
        }
        return (uint8_t *) ptr;
    }

    // read `len` bytes at `off` into `dst`; a short read is only tolerated past `need`
    void pread_full(uint8_t * dst, size_t len, off_t off, size_t need) const {
        size_t got = 0;
        while (got < len) {
            const ssize_t r = pread(fd, dst + got, len - got, off + (off_t) got);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                GGML_ABORT("llama_ple_disk: pread(%s, %zu @ %lld) failed: %s",
                           fname.c_str(), len, (long long) off, strerror(errno));
            }
            if (r == 0) {
                break; // EOF
            }
            got += (size_t) r;
        }
        if (got < need) {
            GGML_ABORT("llama_ple_disk: short read in %s: %zu of %zu bytes at %lld",
                       fname.c_str(), got, need, (long long) off);
        }
    }

    void read_row(int64_t row, uint8_t * dst, uint8_t * bounce) const {
        const off_t off = (off_t) offs + (off_t) row * (off_t) rs;
        if (!direct) {
            pread_full(dst, rs, off, rs);
            return;
        }
        const off_t  a0   = off & ~(off_t) (block - 1);
        const size_t need = (size_t) (off - a0) + rs;
        const size_t len  = ((need + block - 1) / block) * block;
        pread_full(bounce, len, a0, need);
        memcpy(dst, bounce + (off - a0), rs);
    }

    // dequantize distinct row u into the first position that asked for it, then copy it to the others
    void dequant_row(size_t u) const {
        const uint8_t * src   = src_full ? src_full + (size_t) order[runs[u]].first * rs : raw.data() + u * rs;
        float *         first = dst + (size_t) order[runs[u]].second * n_out;
        if (decode) {
            (*decode)(order[runs[u]].first, src, first);
        } else if (to_float) {
            to_float(src, first, ne0);
        } else {
            memcpy(first, src, rs);
        }
        for (uint32_t j = runs[u] + 1; j < runs[u + 1]; ++j) {
            memcpy(dst + (size_t) order[j].second * n_out, first, (size_t) n_out * sizeof(float));
        }
    }

    void run_items(uint8_t * bounce) {
        for (;;) {
            const size_t i0 = next.fetch_add(grain);
            if (i0 >= n_items) {
                break;
            }
            const size_t i1 = std::min(i0 + grain, n_items);
            for (size_t i = i0; i < i1; ++i) {
                if (job == job_kind::read) {
                    read_row(misses[i].first, raw.data() + (size_t) misses[i].second * rs, bounce);
                } else {
                    dequant_row(i);
                }
            }
        }
    }

    void worker() {
        uint8_t * bounce = direct ? alloc_bounce() : nullptr;
        uint64_t  seen   = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(pm);
                cv_work.wait(lk, [&] { return stop || gen != seen; });
                if (stop) {
                    break;
                }
                seen = gen;
            }
            run_items(bounce);
            {
                std::lock_guard<std::mutex> lk(pm);
                if (--pending == 0) {
                    cv_done.notify_one();
                }
            }
        }
        free(bounce);
    }

    // run `kind` over n items; up to serial_max of them stay on the calling thread,
    // which otherwise works alongside the pool instead of waiting for it
    void run_job(job_kind kind, size_t n, size_t g, size_t serial_max) {
        job     = kind;
        n_items = n;
        grain   = g;
        if (direct && bounce0 == nullptr) {
            bounce0 = alloc_bounce();
        }
        if (n_threads <= 1 || n <= serial_max) {
            next = 0;
            run_items(bounce0);
            return;
        }
        if (workers.empty()) {
            workers.reserve(n_threads);
            for (int32_t i = 0; i < n_threads; ++i) {
                workers.emplace_back([this] { worker(); });
            }
        }
        {
            std::lock_guard<std::mutex> lk(pm);
            next    = 0;
            pending = workers.size();
            ++gen;
        }
        cv_work.notify_all();
        run_items(bounce0);
        std::unique_lock<std::mutex> lk(pm);
        cv_done.wait(lk, [&] { return pending == 0; });
    }

    void gather(const int32_t * idx, size_t n, float * out, const row_decoder & dec) {
        std::lock_guard<std::mutex> lk(mtx);
        const auto t0 = std::chrono::steady_clock::now();
        GGML_ASSERT(n < UINT32_MAX);
        GGML_ASSERT(coded == (bool) dec && "a table opened with params.ne_out decodes its rows with the gather's decoder");
        decode = coded ? &dec : nullptr;

        // sort the positions by row so equal rows are adjacent: each distinct row is read and dequantized once
        order.resize(n);
        for (size_t k = 0; k < n; ++k) {
            order[k] = { idx[k], (uint32_t) k };
        }
        std::sort(order.begin(), order.end());
        if (n && (order.front().first < 0 || (int64_t) order.back().first >= nrows)) {
            GGML_ABORT("llama_ple_disk: row index out of range (%d..%d of %lld rows)",
                       order.front().first, order.back().first, (long long) nrows);
        }
        runs.clear();
        for (size_t k = 0; k < n; ++k) {
            if (k == 0 || order[k].first != order[k - 1].first) {
                runs.push_back((uint32_t) k);
            }
        }
        const size_t n_uniq = runs.size();
        runs.push_back((uint32_t) n);

        if (file_map_pending && n_uniq >= 4096) {
            try_file_map();
        }
        const bool use_file_map = n_uniq >= 4096 && file_rows != nullptr;
        if (use_file_map || full_ready.load(std::memory_order_acquire)) {
            const auto t_dq0 = std::chrono::steady_clock::now();
            dst = out; src_full = use_file_map ? file_rows : full_rows;
            run_job(job_kind::dequant, n_uniq, 64, 256);
            dst = nullptr; src_full = nullptr; decode = nullptr;
            st_calls += 1; st_rows += n; st_uniq += n_uniq;
            if (use_file_map) {
                st_mapped += n_uniq;
            } else {
                st_hits += n_uniq;
            }
            const auto t_end = std::chrono::steady_clock::now();
            st_ms += std::chrono::duration<double, std::milli>(t_end - t0).count();
            if (getenv("LLAMA_PLE_STATS")) {
                fprintf(stderr, "ple_gather: rows %zu uniq %zu %s | sort %.1f ms dequant %.1f ms\n", n, n_uniq,
                    use_file_map ? "file-mapped" : "preloaded",
                    std::chrono::duration<double, std::milli>(t_dq0 - t0).count(), std::chrono::duration<double, std::milli>(t_end - t_dq0).count());
            }
            return;
        }
        raw.resize(n_uniq * rs);
        misses.clear();
        for (size_t u = 0; u < n_uniq; ++u) {
            const int32_t row = order[runs[u]].first;
            if (n_slots) {
                const size_t slot = (size_t) row & mask;
                if (tags[slot] == row) {
                    memcpy(raw.data() + u * rs, slab.data() + slot * rs, rs);
                    continue;
                }
            }
            misses.emplace_back(row, (uint32_t) u);
        }

        const auto t_read0 = std::chrono::steady_clock::now();
        if (!misses.empty()) {
            run_job(job_kind::read, misses.size(), 1, 2);
            if (n_slots) {
                for (const auto & m : misses) {
                    const size_t slot = (size_t) m.first & mask;
                    tags[slot] = m.first;
                    memcpy(slab.data() + slot * rs, raw.data() + (size_t) m.second * rs, rs);
                }
            }
        }

        const auto t_dq0 = std::chrono::steady_clock::now();
        dst = out;
        run_job(job_kind::dequant, n_uniq, 64, 256);
        dst = nullptr; decode = nullptr;
        static const bool stats = getenv("LLAMA_PLE_STATS") != nullptr;
        if (stats) {
            const auto t_end = std::chrono::steady_clock::now();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            fprintf(stderr, "ple_gather: rows %zu uniq %zu hits %zu reads %zu | sort %.1f ms read %.1f ms dequant %.1f ms total %.1f ms (%d threads)\n",
                    n, n_uniq, n_uniq - misses.size(), misses.size(), ms(t0, t_read0), ms(t_read0, t_dq0), ms(t_dq0, t_end), ms(t0, t_end), n_threads);
        }

        st_calls += 1;
        st_rows  += n;
        st_uniq  += n_uniq;
        st_hits  += n_uniq - misses.size();
        st_reads += misses.size();
        st_bytes += misses.size() * (direct ? block : rs);
        st_ms    += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
#endif
};

llama_ple_disk::llama_ple_disk(const std::string & fname, size_t offs, ggml_type type, int64_t ne0, int64_t nrows, const params & p)
    : pimpl(std::make_unique<impl>(fname, offs, type, ne0, nrows, p)) {}

llama_ple_disk::~llama_ple_disk() {
    if (pimpl->st_mapped) {
        LLAMA_LOG_INFO("%s: %llu distinct row visits used the file mapping\n",
                       __func__, (unsigned long long) pimpl->st_mapped);
    }
    if (pimpl->st_calls) {
        LLAMA_LOG_INFO("%s: %llu batches, %llu rows gathered (%llu unique): %llu cache hits, %llu disk reads (%.1f MiB), %.1f ms total\n",
                       __func__, (unsigned long long) pimpl->st_calls, (unsigned long long) pimpl->st_rows,
                       (unsigned long long) pimpl->st_uniq, (unsigned long long) pimpl->st_hits,
                       (unsigned long long) pimpl->st_reads, pimpl->st_bytes / (1024.0 * 1024.0), pimpl->st_ms);
    }
}

void llama_ple_disk::gather(const int32_t * idx, size_t n, float * dst, const row_decoder & decode) {
#if defined(_WIN32)
    GGML_UNUSED(idx); GGML_UNUSED(n); GGML_UNUSED(dst); GGML_UNUSED(decode);
    GGML_ABORT("llama_ple_disk: not supported on Windows");
#else
    pimpl->gather(idx, n, dst, decode);
#endif
}

void llama_ple_disk::prefetch(const int32_t * idx, size_t n) const {
#if defined(_WIN32)
    GGML_UNUSED(idx); GGML_UNUSED(n);
#else
    if (pimpl->direct || pimpl->fd < 0 || n == 0) {
        return;
    }
    std::vector<int32_t> uniq;
    uniq.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (idx[i] >= 0 && (int64_t) idx[i] < pimpl->nrows) {
            uniq.push_back(idx[i]);
        }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (const int32_t row : uniq) {
        const off_t off = (off_t) pimpl->offs + (off_t) row * (off_t) pimpl->rs;
        posix_fadvise(pimpl->fd, off, (off_t) pimpl->rs, POSIX_FADV_WILLNEED);
    }
#endif
}

bool llama_ple_disk::page_cached() const { return !pimpl->direct; }

int64_t llama_ple_disk::n_rows()   const { return pimpl->nrows; }
int64_t llama_ple_disk::ne0()      const { return pimpl->ne0;   }
size_t  llama_ple_disk::row_size() const { return pimpl->rs;    }

std::string llama_ple_disk::describe() const {
    return format("%s @ %zu: %lld rows x %lld %s (%zu B/row, %.2f GiB)%s, %s I/O, %d threads, row cache %zu MiB",
                  pimpl->fname.c_str(), pimpl->offs, (long long) pimpl->nrows, (long long) pimpl->ne0,
                  ggml_type_name(pimpl->type), pimpl->rs, (double) pimpl->nrows * pimpl->rs / (1024.0 * 1024.0 * 1024.0),
                  pimpl->coded ? format(" decoded to %lld f32", (long long) pimpl->n_out).c_str() : "",
                  pimpl->direct ? "direct" : "buffered", pimpl->n_threads,
                  pimpl->n_slots * pimpl->rs / (1024 * 1024));
}
