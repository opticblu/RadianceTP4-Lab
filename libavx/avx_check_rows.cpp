/* avx_check_rows.cpp -- embed_lookup_q over a file-backed table, as a model serves it.
 *
 * The geometry table checks the op against libref over a heap buffer. A table in a container is
 * read differently: through a shared row cache, direct file reads for misses and a reader thread
 * one call ahead (avx_ngram.cpp). The failures there are about which bytes arrive (a slot claimed
 * twice, a row decoded from a slot taken over, a wait on an abandoned claim), and libref has no
 * such path, so the reference is the file's own bytes.
 *
 * Two threads act as ranks 0 and 1 of 2 over the same ids, released together, so each claims rows,
 * waits on the other's claims and meets its own claim again when an id repeats. Half the ids come
 * from a small hot set; the rest from a table four times the cache's 2^19 rows, so sets fill and
 * rows are evicted while the other thread may be reading them. Each call also passes the next
 * call's ids as `ahead`, so the reader thread races both ranks.
 *
 * Each output row is compared bit for bit with the file's bytes through the call's scale; a padding
 * id must give a zero row. Rows are 40 codes, so the AVX-512 decode runs one 32-code step plus a
 * masked tail. Direct reads align to the filesystem's reported DIO alignment (ext4, XFS) or to its
 * block size where none is reported (btrfs, tmpfs since Linux 6.6); the case reports which.
 *
 * Each table is written once per process under a name of its own (mkostemp), stays mapped for the
 * rest of the process and is unlinked once the gather has opened it: the ISA levels share the file
 * reads and differ only in the decode. */
#include "avx_check.h"
#include "avx_isa.h"

#include <algorithm>
#include <barrier>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>

#include <cstddef>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__linux__)
#include <dirent.h>
#include <linux/filter.h>
#include <linux/io_uring.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#include <sys/syscall.h>

static bool deny_ring_setup() {
    sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_io_uring_setup, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog prog{ (unsigned short)(sizeof f / sizeof f[0]), f };
    return ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
           ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) == 0;
}

/* The errno of creating a ring as the gather does (avx_ngram.cpp: ReadRing::init), or 0. */
static int ring_probe(bool single_issuer = true) {
    io_uring_params p{};
    if (single_issuer) p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
    const long ring = syscall(__NR_io_uring_setup, 4096, &p);
    if (ring < 0) return errno;
    ::close((int)ring);
    return 0;
}

/* Ring memory can count against the locked-memory limit, which every process of the user shares,
 * so a run beside other io_uring users can be refused one (ENOMEM) for a while. That is the
 * machine, not the gather: the cases name it and skip. */
static const char* const kRingMemory = "io_uring ring memory refused (ENOMEM); the locked-memory "
                                       "limit is shared with this user's other processes";

/* embed_lookup_q's init must accept a process that cannot create an io_uring ring and say why its
 * table reads are slower (Docker's default seccomp profile returns EPERM for io_uring_setup). A
 * child installs that refusal as a seccomp filter; init must then accept a bf16 gather (its table
 * read through synchronous pread instead of the ring), name the Docker option and the pread
 * fallback on stderr, and accept an f32 gather (read as memory). This process must then be accepted
 * whether a ring can be created or not, as in a build sandbox. */
bool ngram_init_case(const Lib& lib) {
    const char* what = "embed_lookup_q's init";
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    if (!r || !r->init) {
        std::printf("  %s: the row has no init\n", what);
        return false;
    }
    RadParam bf16[2]{}, f32[2]{};
    bf16[0].key = f32[0].key = "n_embd";
    bf16[0].kind = f32[0].kind = RAD_P_INT;
    bf16[0].ival = f32[0].ival = 160;
    bf16[1].key = f32[1].key = "dtype";
    bf16[1].kind = f32[1].kind = RAD_P_STR;
    bf16[1].sval = "bf16";
    f32[1].sval = "f32";

    int out[2];
    if (::pipe(out) != 0) {
        std::printf("  %s: pipe: %s\n", what, std::strerror(errno));
        return false;
    }
    std::fflush(nullptr);
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(out[1], 2);
        ::close(out[0]);
        if (!deny_ring_setup()) ::_exit(3);
        void* inst = nullptr;
        const int a = r->init(bf16, 2, 0, 1, &inst);
        if (r->fini && inst) r->fini(inst);
        inst = nullptr;
        const int b = r->init(f32, 2, 0, 1, &inst);
        if (r->fini && inst) r->fini(inst);
        std::fflush(nullptr);
        ::_exit(a == RAD_OK && b == RAD_OK ? 0 : 1);
    }
    ::close(out[1]);
    std::string said;
    char buf[512];
    for (ssize_t k; (k = ::read(out[0], buf, sizeof buf)) > 0;) said.append(buf, (size_t)k);
    ::close(out[0]);
    int ws = 0;
    if (pid < 0 || ::waitpid(pid, &ws, 0) != pid || !WIFEXITED(ws)) {
        std::printf("  %s: the child did not run to the end\n", what);
        return false;
    }
    bool ok = true;
    if (WEXITSTATUS(ws) == 3) {
        std::printf("  %s, where io_uring is refused: SKIPPED -- no seccomp filter can be "
                    "installed here\n", what);
    } else if (WEXITSTATUS(ws) != 0 ||
               said.find("--security-opt seccomp=unconfined") == std::string::npos ||
               said.find("synchronous pread") == std::string::npos) {
        std::printf("  %s, where io_uring is refused: FAIL -- %s; it said: %s\n", what,
                    WEXITSTATUS(ws) ? "the statuses were wrong" : "the reason was not named",
                    said.c_str());
        ok = false;
    } else {
        std::printf("  %s, where io_uring is refused: accepted, naming the Docker option and "
                    "pread\n", what);
    }

    const bool here = ring_probe() == 0;
    void* inst = nullptr;
    const int st = r->init(bf16, 2, 0, 1, &inst);
    if (r->fini && inst) r->fini(inst);
    const bool right = st == RAD_OK;
    std::printf("  %s, in this process (io_uring %s): %s\n", what, here ? "available" : "refused",
                right ? "accepted" : "FAIL");
    return ok && right;
}

/* A table file, written and mapped once per process. */
struct RowTable {
    enum { OK, SKIP, FAIL } state = FAIL;
    std::string path, note;       /* note: the skip or failure reason, or the read granule */
    const uint8_t* tab = nullptr;
    bool unlinked = false;
};

static RowTable* row_table(const std::string& dir, bool bf16, int64_t V, int64_t rb) {
    static std::map<std::pair<std::string, bool>, RowTable> tables;
    const auto key = std::make_pair(dir, bf16);
    if (auto it = tables.find(key); it != tables.end()) return &it->second;
    RowTable& t = tables[key];

    /* A name of its own, so a concurrent run cannot truncate the file under this one's mapping. */
    std::string path = dir + "/rad-avx-check-rows.XXXXXX";
    uint64_t x = 0x9e3779b97f4a7c15ull;
    auto rnd = [&x]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    {
        const int fd = ::mkostemp(path.data(), O_CLOEXEC);
        if (fd < 0) { t.note = "cannot create " + path; return &t; }
        std::vector<uint64_t> chunk(1 << 16);
        bool wrote = true;
        for (int64_t done = 0; done < V * rb && wrote; done += (int64_t)(chunk.size() * 8)) {
            for (auto& w : chunk) w = rnd();
            const size_t want = (size_t)std::min<int64_t>(V * rb - done, (int64_t)chunk.size() * 8);
            wrote = ::write(fd, chunk.data(), want) == (ssize_t)want;
        }
        wrote = wrote && ::fsync(fd) == 0;
        ::close(fd);
        if (!wrote) { ::unlink(path.c_str()); t.note = "short write"; return &t; }
    }
    /* The gather refuses a filesystem without direct I/O (the O_DIRECT open fails, as on tmpfs
     * before Linux 6.6, or it reports a zero DIO alignment), so the case is skipped there. Every
     * other filesystem must work, with or without a reported alignment. */
    bool reported = false;
    {
        const int dfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        struct statx sx {};
        const bool dio = dfd >= 0 &&
                         ::statx(dfd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 &&
                         !((sx.stx_mask & STATX_DIOALIGN) && sx.stx_dio_offset_align == 0);
        reported = (sx.stx_mask & STATX_DIOALIGN) != 0;
        if (dfd >= 0) ::close(dfd);
        if (!dio) {
            ::unlink(path.c_str());
            t.state = RowTable::SKIP;
            t.note = dir + " cannot do direct I/O";
            return &t;
        }
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    void* map = fd < 0 ? MAP_FAILED : mmap(nullptr, (size_t)(V * rb), PROT_READ, MAP_SHARED, fd, 0);
    if (fd >= 0) ::close(fd);
    if (map == MAP_FAILED) { ::unlink(path.c_str()); t.note = "mmap"; return &t; }
    /* The mapping stays for the life of the process. libavx resolves a table to its file once, by
     * the mapping's address range (avx_ngram.cpp: table_file), so no other file may be mapped at
     * these addresses while the process runs. */
    t.tab = static_cast<const uint8_t*>(map);
    t.path = path;
    t.note = reported ? "the alignment the filesystem reports"
                      : "no alignment reported, read by the block size";
    t.state = RowTable::OK;
    return &t;
}

bool row_gather_case(const Lib& lib, const std::string& dir, int64_t calls, uint64_t seed,
                     bool verbose, bool bf16) {
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    const char* what = bf16 ? "embed_lookup_q from a file, bf16 table"
        : "embed_lookup_q from a file";
    if (!r || !r->launch) {
        std::printf("  %s: no row\n", what);
        return false;
    }
    /* A bf16 table has twice the row bytes and no scale, so it exercises the cache and the reads
     * at a row size the E4M3 table never has. */
    /* Misses are io_uring reads. Where a sandbox forbids io_uring the gather refuses every call by
     * design, so the case is skipped with the reason. */
    if (const int e = ring_probe()) {
        std::printf("  %s: SKIPPED -- %s\n", what,
                    e == ENOMEM ? kRingMemory
                                : (std::string("io_uring is unavailable here (") +
                                   std::strerror(e) + ")").c_str());
        return true;
    }
    const int64_t n = 40, V = int64_t(1) << 21, M = 512, hot = 4096;
    const int64_t rb = bf16 ? 2 * n : n;
    const float scale = 0.375f;

    RowTable* rt = row_table(dir, bf16, V, rb);
    if (rt->state == RowTable::SKIP) {
        std::printf("  %s: SKIPPED -- %s\n", what, rt->note.c_str());
        return true;
    }
    if (rt->state != RowTable::OK) {
        std::printf("  %s: %s\n", what, rt->note.c_str());
        return false;
    }
    const char* granule = rt->note.c_str();
    const uint8_t* tab = rt->tab;
    uint64_t x = seed ? seed : 1;
    auto rnd = [&x]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };

    std::vector<int32_t> hotset((size_t)hot);
    for (auto& h : hotset) h = (int32_t)(rnd() % (uint64_t)V);
    std::vector<int32_t> ids((size_t)(calls * M));
    for (int64_t c = 0; c < calls; ++c)
        for (int64_t m = 0; m < M; ++m) {
            const uint64_t v = rnd();
            int32_t& id = ids[(size_t)(c * M + m)];
            if (m > 0 && v % 29 == 0)  id = ids[(size_t)(c * M + m - 1)];   /* repeated in a call */
            else if (v % 16 == 0)      id = -1;                             /* padding */
            else if (v % 16 < 8)       id = hotset[(v >> 8) % (uint64_t)hot];
            else                       id = (int32_t)((v >> 8) % (uint64_t)V);
        }
    uint16_t lut[256];
    for (int b = 0; b < 256; ++b) lut[b] = rad_f32_to_bf16(rad_fp8e4m3_to_f32((uint8_t)b) * scale);

    auto tensor = [](void* p, uint32_t dt, std::initializer_list<int64_t> shape) {
        RadTensor t{};
        t.data = p;
        t.dtype = dt;
        t.rank = (uint32_t)shape.size();
        int i = 0;
        for (int64_t s : shape) t.shape[i++] = s;
        int64_t st = 1;
        for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
        return t;
    };

    std::barrier<> go(2);
    int64_t bad[2] = {0, 0}, refused[2] = {0, 0}, failed[2] = {0, 0};
    /* Each rank thread makes its own ring on its first call. */
    auto rank = [&](int rk) {
        uint16_t sc = rad_f32_to_bf16(scale);
        std::vector<uint16_t> out((size_t)(M * n));
        std::vector<RadTensor> ts = {
            tensor(nullptr, RAD_I32, {M}),
            tensor(const_cast<uint8_t*>(tab), bf16 ? RAD_BF16 : RAD_F8E4M3, {V, n}),
            tensor(bf16 ? nullptr : &sc, RAD_BF16, {1}), tensor(out.data(), RAD_BF16, {M, n}),
            tensor(nullptr, RAD_I32, {M}) };
        RadParam ps[3] = {};
        ps[0].key = "M";       ps[0].kind = RAD_P_INT; ps[0].ival = M;
        ps[1].key = "n_embd";  ps[1].kind = RAD_P_INT; ps[1].ival = n;
        ps[2].key = "n_vocab"; ps[2].kind = RAD_P_INT; ps[2].ival = V;
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = ps; a.n_p = 3;
        a.rank = rk; a.world_size = 2;
        for (int64_t c = 0; c < calls; ++c) {
            ts[0].data = &ids[(size_t)(c * M)];
            /* The last call passes no `ahead` (absent operand). */
            ts[4].data = c + 1 < calls ? &ids[(size_t)((c + 1) * M)] : nullptr;
            std::fill(out.begin(), out.end(), (uint16_t)0xdead);
            go.arrive_and_wait();
            if (const int rc = r->launch(&a, nullptr); rc != RAD_OK) {
                ++refused[rk];
                if (rc != RAD_E_UNSUPPORTED) ++failed[rk];
                continue;
            }
            for (int64_t m = 0; m < M; ++m) {
                const int32_t id = ids[(size_t)(c * M + m)];
                for (int64_t i = 0; i < n; ++i) {
                    uint16_t want = 0;
                    if (id >= 0 && bf16) std::memcpy(&want, tab + ((int64_t)id * n + i) * 2, 2);
                    else if (id >= 0)    want = lut[tab[(int64_t)id * n + i]];
                    if (out[(size_t)(m * n + i)] != want) { ++bad[rk]; break; }
                }
            }
        }
    };
    auto race = [&] {
        bad[0] = bad[1] = refused[0] = refused[1] = failed[0] = failed[1] = 0;
        std::thread t0(rank, 0), t1(rank, 1);
        t0.join();
        t1.join();
    };
    /* Calls refused as unsupported with every delivered row right mean a ring the kernel would
     * not make. Under contention for ring memory the case runs again on fresh threads, which make
     * fresh rings, up to three times; it is skipped by name only if a probe saw ENOMEM meanwhile.
     * Refusals without that evidence fail. */
    bool pressure = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        race();
        const bool ring_refused = refused[0] + refused[1] && bad[0] + bad[1] == 0 &&
                                  failed[0] + failed[1] == 0;
        if (!ring_refused) break;
        if (ring_probe() == ENOMEM) pressure = true;
    }
    /* The gather holds its own descriptor from the first call on, so the name can go. */
    if (!rt->unlinked) {
        ::unlink(rt->path.c_str());
        rt->unlinked = true;
    }
    if (pressure && refused[0] + refused[1] && bad[0] + bad[1] + failed[0] + failed[1] == 0) {
        std::printf("  %s: SKIPPED -- %s\n", what, kRingMemory);
        return true;
    }

    const bool pass = bad[0] + bad[1] + refused[0] + refused[1] == 0;
    if (verbose || !pass)
        std::printf("  %s in %s (%s): %lld calls x 2 ranks, rows wrong %lld/%lld, "
                    "calls refused %lld/%lld %s\n", what, dir.c_str(), granule, (long long)calls,
                    (long long)bad[0], (long long)bad[1], (long long)refused[0],
                    (long long)refused[1], pass ? "ok" : "FAIL");
    else
        std::printf("  %s in %s (%s): %lld calls x 2 ranks, every row exact\n", what, dir.c_str(),
                    granule, (long long)calls);
    return pass;
}

/* A prefill's read-ahead, as the engine drives it (#355): each call gathers one chunk of 65,536
 * rows (4096 tokens of 16 heads) and passes the following eight chunks as `ahead`, the window
 * moving on by one chunk a call, with both ranks passing the same lists. Each row the calls gather
 * must be read from the file about once: each window adds one chunk to what the reader was handed,
 * and what is read ahead must still be in the cache when its chunk is gathered. Handing each window
 * over whole queued every chunk eight times and read ahead the cache's whole 2^19 rows, so rows
 * were evicted before their chunk came and read again, and the reader went on reading after the
 * last call. avx_ngram_reads counts the rows read from table files once the reader is idle; the
 * table is row_gather_case's, so some rows are already cached and read less than once. */
bool row_ahead_case(const Lib& lib, const std::string& dir, bool verbose) {
    const char* what = "embed_lookup_q's read-ahead over a prefill";
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    auto reads = (uint64_t (*)())dlsym(lib.h, "avx_ngram_reads");
    if (!r || !r->launch || !reads) {
        std::printf("  %s: %s\n", what, !reads ? "no avx_ngram_reads export" : "no row");
        return false;
    }
    if (const int e = ring_probe()) {
        std::printf("  %s: SKIPPED -- %s\n", what,
                    e == ENOMEM ? kRingMemory
                                : (std::string("io_uring is unavailable here (") +
                                   std::strerror(e) + ")").c_str());
        return true;
    }
    const int64_t n = 40, V = int64_t(1) << 21, M = 65536, chunks = 12, window = 8;
    RowTable* rt = row_table(dir, false, V, n);
    if (rt->state == RowTable::SKIP) {
        std::printf("  %s: SKIPPED -- %s\n", what, rt->note.c_str());
        return true;
    }
    if (rt->state != RowTable::OK) {
        std::printf("  %s: %s\n", what, rt->note.c_str());
        return false;
    }
    const uint8_t* tab = rt->tab;
    const float scale = 0.375f;
    uint64_t x = 0x2545f4914f6cdd1dull;
    auto rnd = [&x]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    std::vector<int32_t> ids((size_t)(chunks * M));
    for (auto& id : ids) id = (int32_t)(rnd() % (uint64_t)V);
    std::vector<int32_t> distinct(ids);
    std::sort(distinct.begin(), distinct.end());
    const int64_t U = std::unique(distinct.begin(), distinct.end()) - distinct.begin();
    uint16_t lut[256];
    for (int b = 0; b < 256; ++b) lut[b] = rad_f32_to_bf16(rad_fp8e4m3_to_f32((uint8_t)b) * scale);

    auto tensor = [](void* p, uint32_t dt, std::initializer_list<int64_t> shape) {
        RadTensor t{};
        t.data = p;
        t.dtype = dt;
        t.rank = (uint32_t)shape.size();
        int i = 0;
        for (int64_t s : shape) t.shape[i++] = s;
        int64_t st = 1;
        for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
        return t;
    };
    const uint64_t before = reads();
    std::barrier<> go(2);
    int64_t bad[2] = {0, 0}, refused[2] = {0, 0};
    auto rank = [&](int rk) {
        uint16_t sc = rad_f32_to_bf16(scale);
        std::vector<uint16_t> out((size_t)(M * n));
        RadParam ps[3] = {};
        ps[0].key = "M";       ps[0].kind = RAD_P_INT; ps[0].ival = M;
        ps[1].key = "n_embd";  ps[1].kind = RAD_P_INT; ps[1].ival = n;
        ps[2].key = "n_vocab"; ps[2].kind = RAD_P_INT; ps[2].ival = V;
        for (int64_t c = 0; c < chunks; ++c) {
            const int64_t na = std::min(window, chunks - 1 - c) * M;
            std::vector<RadTensor> ts = {
                tensor(&ids[(size_t)(c * M)], RAD_I32, {M}),
                tensor(const_cast<uint8_t*>(tab), RAD_F8E4M3, {V, n}),
                tensor(&sc, RAD_BF16, {1}), tensor(out.data(), RAD_BF16, {M, n}),
                tensor(na ? &ids[(size_t)((c + 1) * M)] : nullptr, RAD_I32, {na}) };
            RadArgs a{};
            a.t = ts.data(); a.n_t = (int)ts.size();
            a.p = ps; a.n_p = 3;
            a.rank = rk; a.world_size = 2;
            go.arrive_and_wait();
            if (r->launch(&a, nullptr) != RAD_OK) { ++refused[rk]; continue; }
            for (int64_t m = 0; m < M; ++m) {
                const uint8_t* row = tab + (int64_t)ids[(size_t)(c * M + m)] * n;
                for (int64_t i = 0; i < n; ++i)
                    if (out[(size_t)(m * n + i)] != lut[row[i]]) { ++bad[rk]; break; }
            }
        }
    };
    std::thread t0(rank, 0), t1(rank, 1);
    t0.join();
    t1.join();
    const uint64_t read = reads() - before;
    const bool exact = bad[0] + bad[1] + refused[0] + refused[1] == 0;
    const bool once = (int64_t)read <= U + U / 10;
    const bool pass = exact && once;
    std::printf("  %s in %s: %lld chunks of %lld rows x 2 ranks, %llu rows read for %lld distinct "
                "(%.2f each)%s%s\n", what, dir.c_str(), (long long)chunks, (long long)M,
                (unsigned long long)read, (long long)U, (double)read / (double)U,
                exact ? ", every row exact" : "", pass ? "" : " FAIL");
    if (!exact || verbose)
        std::printf("    rows wrong %lld/%lld, calls refused %lld/%lld\n", (long long)bad[0],
                    (long long)bad[1], (long long)refused[0], (long long)refused[1]);
    return pass;
}

static int count_open_fds() {
    DIR* d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (struct dirent* e = ::readdir(d))
        if (e->d_name[0] != '.') ++n;
    ::closedir(d);
    return n;
}

/* Repeated init -> mmap -> gather (with read-ahead) -> fini -> munmap cycles alternating two
 * distinct files: verifies that avx_fini_ngram closes the O_DIRECT fd and unmaps the RowCache
 * (no FD leak across reloads) and that reusing the same VA never aliases the previous file. */
bool row_lifecycle_case(const Lib& lib, const std::string& dir, bool verbose) {
    const char* what = "embed_lookup_q init/fini lifecycle";
    const RadKernelInfo* r = lib.row("embed_lookup_q");
    if (!r || !r->init || !r->fini || !r->launch) {
        std::printf("  %s: row missing init/fini/launch\n", what);
        return false;
    }
    if (const int e = ring_probe()) {
        std::printf("  %s: SKIPPED -- %s\n", what,
                    e == ENOMEM ? kRingMemory
                                : (std::string("io_uring is unavailable here (") +
                                   std::strerror(e) + ")").c_str());
        return true;
    }
    constexpr int64_t n = 40, V = 4096, M = 64;
    const size_t bytes = (size_t)(V * n);
    const float scale = 0.5f;
    uint16_t lut[256];
    for (int b = 0; b < 256; ++b) lut[b] = rad_f32_to_bf16(rad_fp8e4m3_to_f32((uint8_t)b) * scale);

    std::string paths[2];
    std::vector<uint8_t> data[2];
    for (int f = 0; f < 2; ++f) {
        paths[f] = dir + "/rad-avx-check-life.XXXXXX";
        const int fd = ::mkostemp(paths[f].data(), O_CLOEXEC);
        if (fd < 0) {
            for (int k = 0; k < f; ++k) ::unlink(paths[k].c_str());
            std::printf("  %s: mkostemp failed\n", what);
            return false;
        }
        data[f].resize(bytes);
        uint64_t x = f == 0 ? 0x1111222233334444ull : 0xaaaabbbbccccddddull;
        for (size_t i = 0; i < bytes; ++i) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            /* Keep finite E4M3 codes (avoid 0x7f / 0xff NaN). */
            uint8_t v = (uint8_t)(x & 0x7eu);
            data[f][i] = f == 0 ? v : (uint8_t)(v | 0x80u);
        }
        size_t off = 0;
        while (off < bytes) {
            const ssize_t w = ::write(fd, data[f].data() + off, bytes - off);
            if (w <= 0) {
                ::close(fd);
                for (int k = 0; k <= f; ++k) ::unlink(paths[k].c_str());
                std::printf("  %s: write failed\n", what);
                return false;
            }
            off += (size_t)w;
        }
        ::close(fd);
    }

    /* Probe O_DIRECT support once; skip if filesystem refuses O_DIRECT. */
    {
        const int dfd = ::open(paths[0].c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (dfd < 0) {
            ::unlink(paths[0].c_str());
            ::unlink(paths[1].c_str());
            std::printf("  %s: SKIPPED -- %s has no O_DIRECT\n", what, dir.c_str());
            return true;
        }
        ::close(dfd);
    }

    const int fds_before = count_open_fds();
    int64_t bad = 0, failed = 0;

    auto tensor = [](void* p, uint32_t dt, std::initializer_list<int64_t> shape) {
        RadTensor t{};
        t.data = p;
        t.dtype = dt;
        t.rank = (uint32_t)shape.size();
        int i = 0;
        for (int64_t s : shape) t.shape[i++] = s;
        int64_t st = 1;
        for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
        return t;
    };

    RadParam init_p[2]{};
    init_p[0].key = "n_embd"; init_p[0].kind = RAD_P_INT; init_p[0].ival = n;
    init_p[1].key = "dtype";  init_p[1].kind = RAD_P_STR; init_p[1].sval = "bf16";

    for (int cyc = 0; cyc < 8; ++cyc) {
        const int f = cyc & 1;
        const int fd = ::open(paths[f].c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) { ++failed; break; }
        void* map = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) { ++failed; break; }

        void* inst = nullptr;
        if (r->init(init_p, 2, 0, 1, &inst) != RAD_OK || !inst) {
            ::munmap(map, bytes);
            ++failed;
            break;
        }

        std::thread worker([&] {
            std::vector<int32_t> ids(M), ahead(M);
            for (int64_t m = 0; m < M; ++m) {
                ids[(size_t)m] = (int32_t)((cyc * 37 + m * 13) % V);
                ahead[(size_t)m] = (int32_t)((cyc * 37 + (m + M) * 13) % V);
            }
            uint16_t sc = rad_f32_to_bf16(scale);
            std::vector<uint16_t> out((size_t)(M * n), 0xdead);
            std::vector<RadTensor> ts = {
                tensor(ids.data(), RAD_I32, {M}),
                tensor(map, RAD_F8E4M3, {V, n}),
                tensor(&sc, RAD_BF16, {1}),
                tensor(out.data(), RAD_BF16, {M, n}),
                tensor(ahead.data(), RAD_I32, {M})
            };
            RadParam ps[3]{};
            ps[0].key = "M";       ps[0].kind = RAD_P_INT; ps[0].ival = M;
            ps[1].key = "n_embd";  ps[1].kind = RAD_P_INT; ps[1].ival = n;
            ps[2].key = "n_vocab"; ps[2].kind = RAD_P_INT; ps[2].ival = V;
            RadArgs a{};
            a.t = ts.data(); a.n_t = (int)ts.size();
            a.p = ps; a.n_p = 3;
            a.rank = 0; a.world_size = 1;
            a.instance = inst;
            if (r->launch(&a, nullptr) != RAD_OK) { ++failed; return; }
            for (int64_t m = 0; m < M; ++m) {
                const uint8_t* row = data[f].data() + (size_t)ids[(size_t)m] * (size_t)n;
                for (int64_t i = 0; i < n; ++i)
                    if (out[(size_t)(m * n + i)] != lut[row[i]]) { ++bad; break; }
            }
        });
        worker.join();
        r->fini(inst);
        ::munmap(map, bytes);
    }

    ::unlink(paths[0].c_str());
    ::unlink(paths[1].c_str());
    const int fds_after = count_open_fds();
    const bool fd_ok = fds_before < 0 || fds_after <= fds_before;
    const bool pass = bad == 0 && failed == 0 && fd_ok;
    std::printf("  %s in %s: 8 alternating cycles, rows wrong %lld, failed %lld, fds %d -> %d %s\n",
                what, dir.c_str(), (long long)bad, (long long)failed, fds_before, fds_after,
                pass ? "ok" : "FAIL");
    if (!pass && verbose)
        std::printf("    expected fds_after <= fds_before and zero wrong/failed rows\n");
    return pass;
}
#endif /* __linux__ */

namespace {
/* Each row contains every E4M3 byte, including signed zero, subnormals, max finite and both
 * NaNs. Row zero also crosses the E8M0 extremes. The last two scales occupy exactly 16 bytes. */
constexpr int64_t V = (1 << 18) + 2, E = 256, G = 32, off = 7;
static_assert(V * (E / G) % 512 == 16 && V * E % 512 == 0);

struct PlaneFile {
    std::string path;
    int fd = -1;
    uint8_t* data = nullptr;
    size_t bytes = 0;

    bool create(const std::string& dir, int64_t width) {
        path = dir + "/rad-avx-check-engram.XXXXXX";
        fd = ::mkstemp(path.data());
        if (fd < 0) return false;
        bytes = (size_t)(V * width);
        std::vector<uint8_t> raw(bytes);
        for (int64_t r = 0; r < V; ++r)
            for (int64_t i = 0; i < width; ++i)
                raw[(size_t)(r * width + i)] = width == E
                    ? (uint8_t)(i + 137 * r + (r >> 8)) : (uint8_t)(120 + (r + i) % 15);
        if (width != E) { raw[0] = 0; raw[1] = 1; raw[2] = 254; raw[4] = 255; }
        if (::write(fd, raw.data(), bytes) != (ssize_t)bytes || ::fsync(fd)) return false;
        void* p = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) return false;
        data = static_cast<uint8_t*>(p);
        return true;
    }
#if defined(__linux__)
    /* After every worker has joined, substitute a write-only fd for this fixture's own direct
     * reader. The kernel returns -EBADF in the CQE. The next fini closes the replacement. */
    bool deny_reads() const {
        struct stat own{}, st{};
        if (::fstat(fd, &own)) return false;
        DIR* d = ::opendir("/proc/self/fd");
        if (!d) return false;
        int reader = -1;
        while (const auto* e = ::readdir(d)) {
            if (e->d_name[0] == '.') continue;
            const int f = std::atoi(e->d_name);
            const int flags = ::fcntl(f, F_GETFL);
            if (flags >= 0 && (flags & O_DIRECT) && ::fstat(f, &st) == 0 &&
                own.st_dev == st.st_dev && own.st_ino == st.st_ino) { reader = f; break; }
        }
        ::closedir(d);
        if (reader < 0) return false;
        const int w = ::open(path.c_str(), O_WRONLY | O_DIRECT | O_CLOEXEC);
        if (w < 0) return false;
        const bool ok = ::dup2(w, reader) == reader;
        ::close(w);
        return ok;
    }
#endif
    ~PlaneFile() {
        if (data) ::munmap(data, bytes);
        if (fd >= 0) { ::close(fd); ::unlink(path.c_str()); }
    }
};

/* Only the forked checker changes settings. Every mode uses a fresh instance of the same DSO. */
void setting(const char* name, const char* value) {
    if (value ? ::setenv(name, value, 1) : ::unsetenv(name)) { std::perror(name); ::_exit(1); }
}
void select_reader(const char* mode, const char* legacy = nullptr, const char* lab = nullptr) {
    setting("RADIANCE_ENGRAM_READER", mode);
    setting("RADIANCE_AVX_DIRECT_CODES", legacy);
    setting("RADIANCE_ENGRAM_ODIRECT", lab);
}

struct Engram {
    const RadKernelInfo *row, *ref;
    uint64_t (*reads)();
    RadParam ps[7] = {RAD_INT("M", 5000), RAD_INT("n_embd", E), RAD_INT("n_vocab", V),
                      RAD_INT("group", G), RAD_INT("vocab_offset", off), RAD_STR("dtype", "bf16"),
                      RAD_F64("mult", 0.375)};
    PlaneFile c{}, s{};

    bool init_is(int expected) const {
        void* inst = nullptr;
        const int st = row->init(ps, 7, 0, 1, &inst);
        const bool ok = st == expected && (st == RAD_OK || !inst);
        if (!ok) std::printf("  Engram init: expected %d, got %d, instance %p\n", expected, st, inst);
        if (inst) row->fini(inst);
        return ok;
    }

    int launch(const RadKernelInfo* k, void* inst, int rk, const std::vector<int64_t>& ids,
               bool wide, uint8_t* codes, uint8_t* scales, std::vector<uint16_t>& out) const {
        auto tensor = [](void* p, uint32_t dt, int64_t rows, int64_t cols) {
            RadTensor t{};
            t.data = p; t.dtype = dt; t.rank = 2;
            t.shape[0] = rows; t.shape[1] = cols; t.stride[0] = cols; t.stride[1] = 1;
            return t;
        };
        const int64_t m = (int64_t)ids.size();
        std::vector<int32_t> narrow;
        if (!wide) narrow.assign(ids.begin(), ids.end());
        out.assign((size_t)(m * E), 0xdead);
        RadTensor ts[] = {wide ? tensor(const_cast<int64_t*>(ids.data()), RAD_I64, m, 1)
                               : tensor(narrow.data(), RAD_I32, m, 1),
                          tensor(codes, RAD_F8E4M3, ps[2].ival, E),
                          tensor(scales, RAD_E8M0, ps[2].ival, E / G),
                          {}, tensor(out.data(), RAD_BF16, m, E)};
        RadArgs a{};
        a.t = ts; a.n_t = 5; a.p = ps; a.n_p = 7; a.rank = rk; a.world_size = 4;
        a.instance = inst;
        return k->launch(&a, nullptr);
    }

    /* Fresh bindings on every run. At 512 B there are two cold codes sectors and one cold
     * scales sector (the tail was verified at bind). All ranks and duplicates must share them. */
    bool gather(const char* mode, const char* decode, int cold, bool stress) const {
        const int ranks = cold ? 4 : 1;
        void* inst[4]{};
        bool ok = true;
        for (int rk = 0; rk < ranks; ++rk)
            ok &= row->init(ps, 7, rk, 4, &inst[rk]) == RAD_OK && inst[rk];
        std::vector<int64_t> ids{off + V - 1, off, off + 1, off + V - 2, off, off + V - 1,
                                 -1, off - 1, off + V};
        for (int pass = 0; ok && pass < (stress ? 4 : 2); ++pass) {
            const bool wide = pass % 2 != 0;
            ids.back() = wide ? (1ll << 32) + off : off + V;  /* truncation would read row 0 */
            if (pass == 2) {
                /* Exceed both 1 MiB caches, then reread while the other ranks are evicting. */
                for (int64_t i = (int64_t)ids.size(); i < 5000; ++i)
                    ids.push_back(off + i * 137 % (V - 2));
            }
            std::vector<uint16_t> want;
            ok = launch(ref, nullptr, 0, ids, wide, c.data, s.data, want) == RAD_OK;
            std::barrier<> go(ranks);
            std::vector<std::thread> workers;
            int rc[4]{};
            const auto before = reads();
            for (int rk = 0; rk < ranks; ++rk) workers.emplace_back([&, rk] {
                std::vector<uint16_t> got;
                go.arrive_and_wait();
                rc[rk] = launch(row, inst[rk], rk, ids, wide, c.data, s.data, got);
                if (rc[rk] == RAD_OK && got != want) {
                    const auto i = std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin();
                    std::printf("  rank %d element %td: bf16 %04x expected %04x\n", rk, i, got[i], want[i]);
                    rc[rk] = RAD_E_STATE;
                }
            });
            for (auto& w : workers) w.join();
            for (int status : rc) ok &= status == RAD_OK;
            const uint64_t n = reads() - before;
            const int expected = pass >= 2 ? -1 : pass == 1 ? 0 : cold;
            ok &= expected < 0 ? n > 0 : n == (uint64_t)expected;
            std::printf("  Engram %s/%s %s x%d %zu rows, %llu reads %s\n", mode, decode,
                        wide ? "i64" : "i32", ranks, ids.size(), (unsigned long long)n, ok ? "ok" : "FAIL");
        }
        for (void* p : inst) if (p) row->fini(p);
        return ok;
    }

    /* Bind successfully before truncation. A formerly full sector now returns just 16 bytes:
     * all four callers must fail, even a waiter retrying an abandoned claim. */
    bool reject_reads(bool two) {
        select_reader(two ? "two-file-direct" : "hybrid");
        std::vector<uint8_t> anon(c.bytes);
        std::vector<uint16_t> out;
        auto refuses = [&](uint8_t* codes, uint8_t* scales) {
            void* inst = nullptr;
            if (row->init(ps, 7, 0, 4, &inst) != RAD_OK || !inst) return false;
            const int st = launch(row, inst, 0, {off}, false, codes, scales, out);
            row->fini(inst);
            return st != RAD_OK;
        };
        ps[2].ival = V - 2;  /* shifted subviews still fit the file; only alignment is wrong */
        if (!refuses(anon.data(), s.data) || !refuses(c.data + 1, s.data)) return false;
        if (two && (!refuses(c.data, anon.data()) || !refuses(c.data, s.data + 1))) return false;
        ps[2].ival = V;
        if (two) {
            /* A private copy-on-write page changes only the mapped tail. The first request
             * asks for row zero, so refusal proves the tail was compared during binding. */
            void* p = ::mmap(nullptr, s.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, s.fd, 0);
            if (p == MAP_FAILED) return false;
            auto* mismatched = static_cast<uint8_t*>(p);
            mismatched[s.bytes - 1] ^= 1;
            const bool rejected = refuses(c.data, mismatched);
            ::munmap(p, s.bytes);
            if (!rejected) return false;
        }
        void* inst = nullptr;
        if (row->init(ps, 7, 0, 4, &inst) != RAD_OK || !inst) return false;
        constexpr int64_t target = V - 2 - 8192;  /* aligned through 64 KiB on both planes */
        const auto& file = two ? s : c;
        const size_t cut = target * (two ? E / G : E);
        const std::vector<uint8_t> suffix(file.data + cut, file.data + file.bytes);
        bool ok = launch(row, inst, 0, {off}, false, c.data, s.data, out) == RAD_OK &&
                  ::ftruncate(file.fd, (off_t)cut + 16) == 0;
        if (ok) {
            std::barrier<> go(4);
            std::thread workers[4];
            int rc[4]{};
            for (int i = 0; i < 4; ++i) workers[i] = std::thread([&, i] {
                std::vector<uint16_t> dst;
                go.arrive_and_wait();
                rc[i] = launch(row, inst, 0, {off + target}, true, c.data, s.data, dst);
            });
            for (auto& w : workers) w.join();
            for (int status : rc) ok &= status == RAD_E_IO;
            /* Restore the actual bytes, including any codes tail at larger DIO alignments.
             * The same key must be claimable again and decode exactly. */
            std::vector<uint16_t> want;
            ok &= ::pwrite(file.fd, suffix.data(), suffix.size(), (off_t)cut) == (ssize_t)suffix.size() &&
                  !::fsync(file.fd) &&
                  launch(ref, nullptr, 0, {off + target}, true, c.data, s.data, want) == RAD_OK &&
                  launch(row, inst, 0, {off + target}, true, c.data, s.data, out) == RAD_OK &&
                  out == want;
#if defined(__linux__)
            ok &= file.deny_reads() &&
                  launch(row, inst, 0, {off + target / 2}, false, c.data, s.data, out) == RAD_E_IO;
#endif
        }
        row->fini(inst);
        std::printf("  Engram %s short read x4 and negative CQE %s\n",
                    two ? "scales" : "codes", ok ? "refused" : "FAIL");
        return ok;
    }
};

bool exercise_engram(const Lib& lib, const Lib& ref, const std::string& dir, bool deny,
                     bool require_direct) {
    Engram t{lib.row("embed_lookup_planes"), ref.row("embed_lookup_planes"),
             (uint64_t (*)())dlsym(lib.h, "avx_ngram_reads")};
    auto fetches = (int (*)(int))dlsym(lib.h, "rad_kernel_fetches_rows");
    if (!t.row || !t.ref || !t.row->init || !t.row->fini || !t.row->launch || !t.ref->launch ||
        !t.reads || !fetches || !lib.isa_force || !lib.isa_detect) return false;
    int k = 0;
    while (k < lib.kernel_count() && lib.kernel_at(k) != t.row) ++k;
    if (k == lib.kernel_count()) return false;
    const char* code = "RADIANCE_ENGRAM_CODE_CACHE_MIB";
    const char* legacy = "RADIANCE_AVX_DIRECT_CACHE_MIB";
    const char* scale = "RADIANCE_ENGRAM_SCALE_CACHE_MIB";
    const char* decode = "RADIANCE_ENGRAM_DECODE";
    const char* stats = "RADIANCE_ENGRAM_STATS";
    setting(stats, "1");
    setting(decode, nullptr);
    setting(code, nullptr);
    setting(legacy, nullptr);
    setting(scale, nullptr);
    if (deny) {
        select_reader("hybrid");
        if (!t.init_is(RAD_E_UNSUPPORTED)) return false;
        select_reader("two-file-direct");
        return t.init_is(RAD_E_UNSUPPORTED);
    }

    const char* invalid[][3] = {{"unknown"}, {nullptr, "1", "1"}, {"mapped", "1"},
                                {"hybrid", "0"}, {"two-file-direct", nullptr, "1"}};
    for (const auto& flags : invalid) {
        select_reader(flags[0], flags[1], flags[2]);
        if (!t.init_is(RAD_E_INVAL)) return false;
    }
    select_reader(nullptr);
    setting(decode, "unknown");
    if (!t.init_is(RAD_E_INVAL)) return false;
    setting(decode, nullptr);
    setting(stats, "yes");
    if (!t.init_is(RAD_E_INVAL)) return false;
    setting(stats, "1");
    select_reader("two-file-direct");
    for (const char* key : {code, legacy, scale}) {
        for (const char* bad : {"", "0", "3", "-1", "8MiB", "18446744073709551615"}) {
            setting(key, bad);
            if (!t.init_is(RAD_E_INVAL)) return false;
        }
        setting(key, nullptr);
    }

    if (!t.c.create(dir, E) || !t.s.create(dir, E / G)) { std::perror("Engram fixture"); return false; }
    unsigned align = 0;
    bool reported = false;
#if defined(__linux__)
    struct statx sx{};
    const int fd = ::open(t.c.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd >= 0) {
        if (::statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && !ring_probe(false)) {
            reported = sx.stx_mask & STATX_DIOALIGN;
            align = reported ? std::max(sx.stx_dio_offset_align, sx.stx_dio_mem_align)
                             : sx.stx_blksize;
        }
        ::close(fd);
    }
#endif
    setting(scale, "1");
    setting(legacy, "1");
    select_reader(nullptr);
    if (fetches(k) || !t.gather("default", "auto", 0, false)) return false;
    select_reader(nullptr, nullptr, "1");
    if (!fetches(k) || !t.gather("legacy-lab", "auto", 0, false)) return false;
    if (align) {
        select_reader(nullptr, "1");
        if (!fetches(k) || !t.gather("legacy-hybrid", "auto", -1, false)) return false;
        select_reader("hybrid", "1");
        if (!t.init_is(RAD_OK)) return false;
    }
    setting(code, "1");
    setting(legacy, "invalid");   /* explicitly configured capacity takes precedence */
    const bool avx2 = lib.isa_detect() >= AVX_LEVEL_AVX2;
    if (avx2 && lib.isa_force(AVX_LEVEL_AVX2) != AVX_LEVEL_AVX2) return false;
    if (!avx2) {
        select_reader("mapped");
        setting(decode, "avx2");
        if (!t.init_is(RAD_E_UNSUPPORTED)) return false;
    }
    for (const char* branch : {"scalar", "avx2"}) {
        if (!avx2 && std::strcmp(branch, "avx2") == 0) continue;
        setting(decode, branch);
        select_reader("mapped");
        if (fetches(k) || !t.gather("mapped", branch, 0, false)) return false;
        select_reader("lab-as-shipped");
        if (!fetches(k) || !t.gather("lab-as-shipped", branch, 0, false)) return false;
        if (!align) continue;
        select_reader("hybrid");
        if (!fetches(k) || !t.gather("hybrid", branch, -1, true)) return false;
        select_reader("two-file-direct");
        const int cold = t.c.bytes % align ? 2 : 3;
        if (!fetches(k) || !t.gather("two-file-direct", branch, cold, true)) return false;
    }
    if (!align) {
        std::printf("  Engram strict readers: %s (io_uring or direct I/O unavailable in %s)\n",
                    require_direct ? "FAIL" : "SKIPPED", dir.c_str());
        return !require_direct;
    }
    /* With stats disabled even avx_ngram_reads stays unchanged on a cold strict gather. */
    setting(stats, "0");
    setting(decode, nullptr);
    select_reader("two-file-direct");
    std::fflush(stderr);
    const auto before = ::lseek(STDERR_FILENO, 0, SEEK_CUR);
    if (!t.gather("stats-off", "auto", 0, false)) return false;
    std::fflush(stderr);
    /* Without STATX_DIOALIGN the alignment probe can independently emit a diagnostic. */
    if (reported && ::lseek(STDERR_FILENO, 0, SEEK_CUR) != before) return false;
    setting(stats, "1");
    return t.reject_reads(false) && t.reject_reads(true);
}

bool check_engram_stats(std::FILE* log, bool strict, bool avx2) {
    bool lab = false, eof = false, scalar = false, vector = false, shorts[2]{};
    char line[2048];
    std::rewind(log);
    while (std::fgets(line, sizeof line, log)) {
        auto has = [&](const char* s) { return std::strstr(line, s) != nullptr; };
        if (!has("libavx: engram_stats ")) continue;
        if (!has(" sync_fallback=0 ")) return false;
        if (has(" mode=lab-as-shipped ")) {
            if (!has(" mapped_fallback=2 ") || !has(" sqes=0 ")) return false;
            lab = true;
        } else if (!has(" mapped_fallback=0 ")) return false;
        scalar |= has(" decode=scalar ");
        vector |= has(" decode=avx2 ");
        if (has(" mode=two-file-direct ") || has(" mode=hybrid ")) {
            strict = true;
            const int plane = has(" plane=scales ");
            if (plane && has(" eof_completions=1 ")) eof = true;
            if (has(" short_reads=") && !has(" short_reads=0 ")) shorts[plane] = true;
        }
    }
    return lab && scalar && (!avx2 || vector) && (!strict || (eof && shorts[0] && shorts[1]));
}

} // namespace

/* Run before any reader or OpenMP threads. Isolate seccomp and the environment from the other
 * geometries, but run all mode switches in one process. Bound a wait on a leaked claim. */
bool engram_case(const Check& ck, const std::string& dir) {
#if defined(__linux__)
    const bool require_direct = !ck.only_op.empty();
#else
    const bool require_direct = false;
#endif
    for (bool deny : {true, false}) {
        std::fflush(nullptr);
        std::FILE* log = std::tmpfile();   /* a pipe could fill while waiting for the ranks */
        if (!log) { std::perror("Engram log"); return false; }
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::alarm(120);
            if (::dup2(::fileno(log), STDERR_FILENO) < 0) ::_exit(1);
#if defined(__linux__)
            if (deny && !deny_ring_setup() && !ring_probe(false)) {
                std::printf("  Engram ring refusal: %s (no seccomp filter available)\n",
                            require_direct ? "FAIL" : "SKIPPED");
                std::fflush(nullptr);
                ::_exit(require_direct ? 1 : 0);
            }
#endif
            const bool ok = exercise_engram(*ck.lib, *ck.ref, dir, deny, require_direct);
            std::fflush(nullptr);
            ::_exit(ok ? 0 : 1);
        }
        int ws = 0;
        bool ok = pid > 0 && ::waitpid(pid, &ws, 0) == pid && WIFEXITED(ws) && !WEXITSTATUS(ws);
        if (ok && !deny)
            ok = check_engram_stats(log, require_direct, ck.lib->isa_detect() >= AVX_LEVEL_AVX2);
        if (!ok || ck.verbose) {
            std::rewind(log);
            char line[2048];
            while (std::fgets(line, sizeof line, log)) std::fputs(line, stderr);
        }
        std::fclose(log);
        if (!ok) {
            std::printf("  Engram %s FAIL (wait status %d)\n", deny ? "ring refusal" : "readers/stats", ws);
            return false;
        }
    }
    return true;
}
