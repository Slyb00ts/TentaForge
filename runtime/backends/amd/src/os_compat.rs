// Description: What this backend takes from the Unix descriptor world, and an inert stand-in where
// there is none.
//
//! The KFD backend is Linux-only: `/dev/kfd`, `ioctl`, `mmap` and the relay socket do not exist on
//! Windows. The crate still compiles there — `tenta` names its types — and every road that would
//! reach the kernel answers a refusal: no card is discovered, `mmap` reports `MAP_FAILED`, `ioctl`
//! fails and a socket cannot be made, so `BACKEND_AVAILABLE` is `false` and nothing is ever opened.

#[cfg(unix)]
pub(crate) use std::os::fd::{AsRawFd, RawFd};
#[cfg(unix)]
pub(crate) use std::os::unix::net::UnixStream;

#[cfg(windows)]
pub(crate) use inert::{AsRawFd, KfdUnixStream as UnixStream, RawFd};

#[cfg(windows)]
#[allow(dead_code)]
pub(crate) mod inert {
    use std::fs::File;
    use std::io::{self, Read, Write};
    use std::net::Shutdown;
    use std::path::Path;
    use std::time::Duration;

    pub(crate) type RawFd = i32;

    pub(crate) trait AsRawFd {
        fn as_raw_fd(&self) -> RawFd;
    }

    impl AsRawFd for File {
        fn as_raw_fd(&self) -> RawFd {
            -1
        }
    }

    impl<T: AsRawFd + ?Sized> AsRawFd for std::sync::Arc<T> {
        fn as_raw_fd(&self) -> RawFd {
            (**self).as_raw_fd()
        }
    }

    fn unsupported<T>() -> io::Result<T> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "the KFD relay socket does not exist on Windows",
        ))
    }

    /// A socket that cannot be made: every constructor refuses.
    #[derive(Debug)]
    pub(crate) struct KfdUnixStream(());

    impl KfdUnixStream {
        pub(crate) fn connect(_path: impl AsRef<Path>) -> io::Result<Self> {
            unsupported()
        }
        pub(crate) fn pair() -> io::Result<(Self, Self)> {
            unsupported()
        }
        pub(crate) fn try_clone(&self) -> io::Result<Self> {
            unsupported()
        }
        pub(crate) fn shutdown(&self, _how: Shutdown) -> io::Result<()> {
            unsupported()
        }
        pub(crate) fn set_read_timeout(&self, _timeout: Option<Duration>) -> io::Result<()> {
            unsupported()
        }
        pub(crate) fn set_write_timeout(&self, _timeout: Option<Duration>) -> io::Result<()> {
            unsupported()
        }
        pub(crate) fn set_nonblocking(&self, _nonblocking: bool) -> io::Result<()> {
            unsupported()
        }
    }

    /// A stream that holds nothing still ends its life like one that does, so a `drop(stream)`
    /// written for the Unix socket means the same here.
    impl Drop for KfdUnixStream {
        fn drop(&mut self) {}
    }

    impl Read for KfdUnixStream {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            unsupported()
        }
    }
    impl Read for &KfdUnixStream {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            unsupported()
        }
    }
    impl Write for KfdUnixStream {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            unsupported()
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    impl Write for &KfdUnixStream {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            unsupported()
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
}

/// The libc words this backend calls, where libc exists: the three of the KFD road, and the three
/// of registered user pages and their miss workers (ADR-0068 §4.3, §6.2): `madvise` and `mlock` for
/// the pages a card reads in place, `sched_setaffinity` for the workers that compute what it misses.
#[cfg(unix)]
pub(crate) mod libc_words {
    use super::RawFd;
    use std::ffi::c_void;

    unsafe extern "C" {
        pub(crate) fn mmap(
            address: *mut c_void,
            length: usize,
            protection: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        pub(crate) fn munmap(address: *mut c_void, length: usize) -> i32;
        pub(crate) fn ioctl(fd: RawFd, request: usize, ...) -> i32;
        pub(crate) fn madvise(address: *mut c_void, length: usize, advice: i32) -> i32;
        pub(crate) fn mlock(address: *const c_void, length: usize) -> i32;
    }

    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        pub(crate) fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }

    /// Where a thread cannot be pinned (macOS): refused as the kernel would refuse an empty mask.
    #[cfg(not(target_os = "linux"))]
    pub(crate) unsafe fn sched_setaffinity(_pid: i32, _size: usize, _mask: *const u64) -> i32 {
        -1
    }
}

/// The same words on Windows, each failing the way the kernel would refuse: `mmap` answers
/// `MAP_FAILED`, `munmap` and `ioctl` answer `-1`.
#[cfg(windows)]
pub(crate) mod libc_words {
    use super::RawFd;
    use std::ffi::c_void;

    pub(crate) unsafe fn mmap(
        _address: *mut c_void,
        _length: usize,
        _protection: i32,
        _flags: i32,
        _fd: i32,
        _offset: i64,
    ) -> *mut c_void {
        usize::MAX as *mut c_void
    }
    pub(crate) unsafe fn munmap(_address: *mut c_void, _length: usize) -> i32 {
        -1
    }
    pub(crate) unsafe fn ioctl<T>(_fd: RawFd, _request: usize, _argument: &mut T) -> i32 {
        -1
    }
    pub(crate) unsafe fn madvise(_address: *mut c_void, _length: usize, _advice: i32) -> i32 {
        -1
    }
    pub(crate) unsafe fn mlock(_address: *const c_void, _length: usize) -> i32 {
        -1
    }
    pub(crate) unsafe fn sched_setaffinity(_pid: i32, _size: usize, _mask: *const u64) -> i32 {
        -1
    }
}
