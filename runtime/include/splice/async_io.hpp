// SPLICE runtime — asynchronous direct (unbuffered) file reads behind one interface.
//
//   Windows : "ioring"  Windows 11 I/O rings (CreateIoRing/BuildIoRingReadFile) — the io_uring analogue
//             "iocp"    overlapped ReadFile + I/O completion port (FILE_FLAG_NO_BUFFERING)
//   Linux   : "io_uring" liburing (O_DIRECT)       [compiled when <liburing.h> is available]
//             "threadpool" pread(O_DIRECT) on worker threads (portable fallback)
//
// Direct I/O requires sector-aligned offsets, lengths and buffer addresses (4 KiB is safe on
// NVMe); expert blobs in SPLICE are packed at 4 KiB granularity for exactly this reason.
#pragma once

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "platform.hpp"

#if defined(_WIN32)
#if defined(NTDDI_WIN10_CO) && (NTDDI_VERSION >= NTDDI_WIN10_CO)
#include <ioringapi.h>
#define SPLICE_HAVE_IORING 1
#endif
#else
#include <errno.h>
#if defined(__linux__) && __has_include(<liburing.h>)
#define splice __glibc_splice_syscall
#include <liburing.h>
#undef splice
#define SPLICE_HAVE_LIBURING 1
#endif
#endif

namespace splice {

struct ReadReq {
  uint64_t offset;
  uint32_t length;
  void* buf;
  uint64_t tag;
};
struct ReadDone {
  uint64_t tag;
  int64_t bytes;   // bytes transferred
  int64_t error;   // 0 = success, otherwise OS error / HRESULT / -errno
};

class AsyncReader {
 public:
  virtual ~AsyncReader() = default;
  virtual const char* name() const = 0;
  // direct=true bypasses the OS page cache (O_DIRECT / FILE_FLAG_NO_BUFFERING).
  virtual bool open(const std::string& path, bool direct, unsigned max_inflight, std::string& err) = 0;
  virtual bool enqueue(const ReadReq& r, std::string& err) = 0;  // stage one request
  virtual bool submit(std::string& err) = 0;                     // hand staged requests to the kernel
  // Reap completions; blocks until at least min_wait are available (0 = non-blocking poll).
  virtual int reap(ReadDone* out, int max_out, int min_wait, std::string& err) = 0;
  virtual uint64_t size() const = 0;
  virtual void close() = 0;
};

#if defined(_WIN32)
inline std::string win_err(const char* what, DWORD code = GetLastError()) {
  char msg[256] = {0};
  FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg, sizeof msg, nullptr);
  std::string m(msg);
  while (!m.empty() && (m.back() == '\n' || m.back() == '\r')) m.pop_back();
  return std::string(what) + " failed (" + std::to_string(code) + "): " + m;
}

inline HANDLE open_read_handle(const std::string& path, bool direct, uint64_t* size, std::string& err) {
  DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : 0);
  HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
  if (h == INVALID_HANDLE_VALUE) { err = win_err("CreateFileW"); return h; }
  LARGE_INTEGER sz{};
  GetFileSizeEx(h, &sz);
  *size = (uint64_t)sz.QuadPart;
  return h;
}

// ---------------------------------------------------------------------------------------------
class IocpReader final : public AsyncReader {
 public:
  const char* name() const override { return "iocp"; }
  bool open(const std::string& path, bool direct, unsigned max_inflight, std::string& err) override {
    close();
    file_ = open_read_handle(path, direct, &size_, err);
    if (file_ == INVALID_HANDLE_VALUE) return false;
    port_ = CreateIoCompletionPort(file_, nullptr, 1, 0);
    if (!port_) { err = win_err("CreateIoCompletionPort"); CloseHandle(file_); file_ = INVALID_HANDLE_VALUE; return false; }
    ops_.resize(max_inflight);
    free_.clear();
    for (unsigned i = 0; i < max_inflight; ++i) free_.push_back(i);
    return true;
  }
  bool enqueue(const ReadReq& r, std::string&) override { staged_.push_back(r); return true; }
  bool submit(std::string& err) override {
    for (const ReadReq& r : staged_) {
      if (free_.empty()) { err = "iocp: more requests than max_inflight"; return false; }
      unsigned slot = free_.back();
      free_.pop_back();
      Op& op = ops_[slot];
      std::memset(&op.ov, 0, sizeof op.ov);
      op.ov.Offset = (DWORD)(r.offset & 0xffffffffu);
      op.ov.OffsetHigh = (DWORD)(r.offset >> 32);
      op.tag = r.tag;
      op.slot = slot;
      if (!ReadFile(file_, r.buf, r.length, nullptr, &op.ov)) {
        DWORD e = GetLastError();
        if (e != ERROR_IO_PENDING) { failed_.push_back({r.tag, 0, (int64_t)e}); free_.push_back(slot); }
      }
    }
    staged_.clear();
    return true;
  }
  int reap(ReadDone* out, int max_out, int min_wait, std::string& err) override {
    int n = 0;
    while (!failed_.empty() && n < max_out) { out[n++] = failed_.front(); failed_.pop_front(); }
    OVERLAPPED_ENTRY ents[64];
    while (n < max_out) {
      ULONG got = 0;
      DWORD timeout = (n < min_wait) ? INFINITE : 0;
      ULONG want = (ULONG)std::min<int>(64, max_out - n);
      if (!GetQueuedCompletionStatusEx(port_, ents, want, &got, timeout, FALSE)) {
        DWORD e = GetLastError();
        if (e == WAIT_TIMEOUT) break;
        err = win_err("GetQueuedCompletionStatusEx", e);
        return -1;
      }
      for (ULONG i = 0; i < got; ++i) {
        Op* op = CONTAINING_RECORD(ents[i].lpOverlapped, Op, ov);
        const int64_t status = (int64_t)(LONG)op->ov.Internal;  // NTSTATUS
        out[n++] = {op->tag, (int64_t)ents[i].dwNumberOfBytesTransferred, status};
        free_.push_back(op->slot);
      }
      if (got == 0) break;
    }
    return n;
  }
  uint64_t size() const override { return size_; }
  void close() override {
    if (port_) CloseHandle(port_);
    if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    port_ = nullptr; file_ = INVALID_HANDLE_VALUE;
  }
  ~IocpReader() override { close(); }

 private:
  struct Op { OVERLAPPED ov; uint64_t tag; unsigned slot; };
  HANDLE file_ = INVALID_HANDLE_VALUE, port_ = nullptr;
  uint64_t size_ = 0;
  std::vector<Op> ops_;
  std::vector<unsigned> free_;
  std::vector<ReadReq> staged_;
  std::deque<ReadDone> failed_;
};

#if SPLICE_HAVE_IORING
// ---------------------------------------------------------------------------------------------
class IoRingReader final : public AsyncReader {
 public:
  const char* name() const override { return "ioring"; }
  bool open(const std::string& path, bool direct, unsigned max_inflight, std::string& err) override {
    close();
    IORING_CAPABILITIES caps{};
    HRESULT hr = QueryIoRingCapabilities(&caps);
    if (FAILED(hr)) { err = "QueryIoRingCapabilities hr=" + std::to_string((long)hr); return false; }
    version_ = (int)caps.MaxVersion;
    file_ = open_read_handle(path, direct, &size_, err);
    if (file_ == INVALID_HANDLE_VALUE) return false;
    UINT32 sq = 1;
    while (sq < 2 * max_inflight) sq <<= 1;
    sq = std::min<UINT32>(sq, caps.MaxSubmissionQueueSize);
    IORING_CREATE_FLAGS flags{IORING_CREATE_REQUIRED_FLAGS_NONE, IORING_CREATE_ADVISORY_FLAGS_NONE};
    hr = CreateIoRing(caps.MaxVersion, flags, sq, std::min<UINT32>(2 * sq, caps.MaxCompletionQueueSize), &ring_);
    if (FAILED(hr)) { err = "CreateIoRing hr=" + std::to_string((long)hr); CloseHandle(file_); file_ = INVALID_HANDLE_VALUE; return false; }
    return true;
  }
  bool enqueue(const ReadReq& r, std::string& err) override {
    HRESULT hr = BuildIoRingReadFile(ring_, IoRingHandleRefFromHandle(file_), IoRingBufferRefFromPointer(r.buf),
                                     r.length, r.offset, (UINT_PTR)r.tag, IOSQE_FLAGS_NONE);
    if (hr == IORING_E_SUBMISSION_QUEUE_FULL) {
      if (!submit(err)) return false;
      hr = BuildIoRingReadFile(ring_, IoRingHandleRefFromHandle(file_), IoRingBufferRefFromPointer(r.buf), r.length,
                               r.offset, (UINT_PTR)r.tag, IOSQE_FLAGS_NONE);
    }
    if (FAILED(hr)) { err = "BuildIoRingReadFile hr=" + std::to_string((long)hr); return false; }
    return true;
  }
  bool submit(std::string& err) override {
    UINT32 submitted = 0;
    HRESULT hr = SubmitIoRing(ring_, 0, 0, &submitted);
    if (FAILED(hr)) { err = "SubmitIoRing hr=" + std::to_string((long)hr); return false; }
    return true;
  }
  int reap(ReadDone* out, int max_out, int min_wait, std::string& err) override {
    int n = pop(out, max_out);
    const int target_wait = std::min(min_wait, max_out);
    if (n < target_wait) {
      UINT32 submitted = 0;
      HRESULT hr = SubmitIoRing(ring_, (UINT32)(target_wait - n), INFINITE, &submitted);
      if (FAILED(hr) && hr != HRESULT_FROM_WIN32(WAIT_TIMEOUT)) { err = "SubmitIoRing(wait) hr=" + std::to_string((long)hr); return -1; }
      n += pop(out + n, max_out - n);
    }
    return n;
  }
  uint64_t size() const override { return size_; }
  int version() const { return version_; }
  void close() override {
    if (ring_) CloseIoRing(ring_);
    if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    ring_ = nullptr; file_ = INVALID_HANDLE_VALUE;
  }
  ~IoRingReader() override { close(); }

 private:
  int pop(ReadDone* out, int max_out) {
    int n = 0;
    IORING_CQE cqe;
    while (n < max_out && PopIoRingCompletion(ring_, &cqe) == S_OK)
      out[n++] = {(uint64_t)cqe.UserData, (int64_t)cqe.Information, SUCCEEDED(cqe.ResultCode) ? 0 : (int64_t)cqe.ResultCode};
    return n;
  }
  HIORING ring_ = nullptr;
  HANDLE file_ = INVALID_HANDLE_VALUE;
  uint64_t size_ = 0;
  int version_ = 0;
};
#endif  // SPLICE_HAVE_IORING

#else  // ---------------------------------------- POSIX -------------------------------------------

inline int open_direct_fd(const std::string& path, bool direct, uint64_t* size, std::string& err) {
  int flags = O_RDONLY;
#ifdef O_DIRECT
  if (direct) flags |= O_DIRECT;
#endif
  int fd = ::open(path.c_str(), flags);
  if (fd < 0) { err = "open(" + path + ") errno=" + std::to_string(errno); return -1; }
  struct stat st{};
  fstat(fd, &st);
  *size = (uint64_t)st.st_size;
  return fd;
}

#if SPLICE_HAVE_LIBURING
class IoUringReader final : public AsyncReader {
 public:
  const char* name() const override { return "io_uring"; }
  bool open(const std::string& path, bool direct, unsigned max_inflight, std::string& err) override {
    close();
    fd_ = open_direct_fd(path, direct, &size_, err);
    if (fd_ < 0) return false;
    unsigned entries = 1;
    while (entries < 2 * max_inflight && entries < 16384u) entries <<= 1;
    int r = io_uring_queue_init(entries, &ring_, 0);
    if (r < 0) { err = "io_uring_queue_init: " + std::to_string(r); ::close(fd_); fd_ = -1; return false; }
    init_ = true;
    return true;
  }
  bool enqueue(const ReadReq& r, std::string& err) override {
    io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
    if (!sqe) {
      int sr = io_uring_submit(&ring_);
      if (sr < 0) { err = "io_uring_submit(flush): " + std::to_string(sr); return false; }
      sqe = io_uring_get_sqe(&ring_);
    }
    if (!sqe) { err = "io_uring: SQ full"; return false; }
    io_uring_prep_read(sqe, fd_, r.buf, r.length, r.offset);
    io_uring_sqe_set_data64(sqe, r.tag);
    return true;
  }
  bool submit(std::string& err) override {
    int r = io_uring_submit(&ring_);
    if (r < 0) { err = "io_uring_submit: " + std::to_string(r); return false; }
    return true;
  }
  int reap(ReadDone* out, int max_out, int min_wait, std::string& err) override {
    int n = 0;
    io_uring_cqe* cqe = nullptr;
    if (min_wait > 0 && max_out > 0) {
      unsigned wait_nr = (unsigned)std::min(min_wait, max_out);
      int r;
      do {
        r = io_uring_wait_cqe_nr(&ring_, &cqe, wait_nr);
      } while (r == -EINTR);
      if (r < 0) { err = "io_uring_wait_cqe_nr: " + std::to_string(r); return -1; }
    }
    while (n < max_out && io_uring_peek_cqe(&ring_, &cqe) == 0 && cqe) {
      out[n++] = {io_uring_cqe_get_data64(cqe), cqe->res >= 0 ? (int64_t)cqe->res : 0, cqe->res < 0 ? (int64_t)cqe->res : 0};
      io_uring_cqe_seen(&ring_, cqe);
    }
    return n;
  }
  uint64_t size() const override { return size_; }
  void close() override {
    if (init_) io_uring_queue_exit(&ring_);
    if (fd_ >= 0) ::close(fd_);
    init_ = false; fd_ = -1;
  }
  ~IoUringReader() override { close(); }

 private:
  io_uring ring_{};
  bool init_ = false;
  int fd_ = -1;
  uint64_t size_ = 0;
};
#endif  // SPLICE_HAVE_LIBURING

class ThreadPoolReader final : public AsyncReader {
 public:
  const char* name() const override { return "threadpool"; }
  bool open(const std::string& path, bool direct, unsigned max_inflight, std::string& err) override {
    fd_ = open_direct_fd(path, direct, &size_, err);
    if (fd_ < 0) return false;
    for (unsigned i = 0; i < max_inflight; ++i) workers_.emplace_back([this] { run(); });
    return true;
  }
  bool enqueue(const ReadReq& r, std::string&) override { staged_.push_back(r); return true; }
  bool submit(std::string&) override {
    { std::lock_guard<std::mutex> g(m_); for (auto& r : staged_) q_.push_back(r); }
    staged_.clear();
    cv_.notify_all();
    return true;
  }
  int reap(ReadDone* out, int max_out, int min_wait, std::string&) override {
    std::unique_lock<std::mutex> g(m_);
    done_cv_.wait(g, [&] { return (int)done_.size() >= std::min(min_wait, max_out); });
    int n = 0;
    while (n < max_out && !done_.empty()) { out[n++] = done_.front(); done_.pop_front(); }
    return n;
  }
  uint64_t size() const override { return size_; }
  void close() override {
    { std::lock_guard<std::mutex> g(m_); stop_ = true; }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
    workers_.clear();
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }
  ~ThreadPoolReader() override { close(); }

 private:
  void run() {
    for (;;) {
      ReadReq r;
      {
        std::unique_lock<std::mutex> g(m_);
        cv_.wait(g, [&] { return stop_ || !q_.empty(); });
        if (stop_ && q_.empty()) return;
        r = q_.front();
        q_.pop_front();
      }
      ssize_t got = pread(fd_, r.buf, r.length, (off_t)r.offset);
      {
        std::lock_guard<std::mutex> g(m_);
        done_.push_back({r.tag, got >= 0 ? (int64_t)got : 0, got >= 0 ? 0 : (int64_t)-errno});
      }
      done_cv_.notify_one();
    }
  }
  int fd_ = -1;
  uint64_t size_ = 0;
  bool stop_ = false;
  std::vector<std::thread> workers_;
  std::vector<ReadReq> staged_;
  std::deque<ReadReq> q_;
  std::deque<ReadDone> done_;
  std::mutex m_;
  std::condition_variable cv_, done_cv_;
};
#endif  // _WIN32

inline std::vector<std::string> available_backends() {
#if defined(_WIN32)
  std::vector<std::string> v;
#if SPLICE_HAVE_IORING
  v.push_back("ioring");
#endif
  v.push_back("iocp");
  return v;
#else
  std::vector<std::string> v;
#if SPLICE_HAVE_LIBURING
  v.push_back("io_uring");
#endif
  v.push_back("threadpool");
  return v;
#endif
}

inline std::unique_ptr<AsyncReader> make_reader(const std::string& name) {
#if defined(_WIN32)
#if SPLICE_HAVE_IORING
  if (name == "ioring") return std::make_unique<IoRingReader>();
#endif
  if (name == "iocp") return std::make_unique<IocpReader>();
#else
#if SPLICE_HAVE_LIBURING
  if (name == "io_uring") return std::make_unique<IoUringReader>();
#endif
  if (name == "threadpool") return std::make_unique<ThreadPoolReader>();
#endif
  return nullptr;
}

}  // namespace splice
