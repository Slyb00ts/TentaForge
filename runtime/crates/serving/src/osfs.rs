// Description: The few operating-system file words this crate needs that differ between Unix and
// Windows, in one place.
//
//! Unix gives a file a mode (`0600`, `0700`), positional reads and a Unix-domain socket. Windows
//! has none of the three in `std`: a directory under the user's profile is already readable by its
//! owner alone through ACL inheritance, positional reads are `seek_read`, and the member relay
//! socket does not exist (a tensor group across processes is refused there). Every Unix call site
//! of the crate goes through this module so the platform split is stated once.

use std::ffi::OsStr;
use std::fs::{Metadata, OpenOptions};
use std::io;
use std::path::Path;

#[cfg(unix)]
pub(crate) use std::os::unix::fs::FileExt;
#[cfg(windows)]
pub(crate) use windows_positional::ServingFileExt as FileExt;

#[cfg(windows)]
mod windows_positional {
    use std::fs::File;
    use std::io;
    use std::os::windows::fs::FileExt as WindowsFileExt;

    pub(crate) trait ServingFileExt {
        fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<usize>;

        fn read_exact_at(&self, mut buffer: &mut [u8], mut offset: u64) -> io::Result<()> {
            while !buffer.is_empty() {
                match self.read_at(buffer, offset) {
                    Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                    Ok(read) => {
                        buffer = buffer.split_at_mut(read).1;
                        offset += read as u64;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        }
    }

    impl ServingFileExt for File {
        fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<usize> {
            self.seek_read(buffer, offset)
        }
    }
}

/// Asks for a new file readable and writable by its owner alone: mode `0600` on Unix, the parent's
/// inherited ACL on Windows.
pub(crate) fn owner_only(options: &mut OpenOptions) -> &mut OpenOptions {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600)
    }
    #[cfg(not(unix))]
    options
}

/// Creates `directory` (and, with `recursive`, its parents) owner-only: mode `0700` on Unix, the
/// parent's inherited ACL on Windows.
pub(crate) fn create_private_dir(directory: &Path, recursive: bool) -> io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(recursive);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(directory)
}

/// Makes an existing directory owner-only where the platform has modes; a no-op on Windows.
pub(crate) fn restrict_dir(directory: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o700))
    }
    #[cfg(not(unix))]
    {
        let _ = directory;
        Ok(())
    }
}

/// The mode bits that let anybody but the owner at a file (`Some(mode & 0o777)`), or `None` when
/// it is owner-only — and always `None` on Windows, which has no mode: a key file there is as
/// private as the profile directory it lives in.
pub(crate) fn exposed_mode(metadata: &Metadata) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = metadata.permissions().mode();
        (mode & 0o077 != 0).then_some(mode & 0o777)
    }
    #[cfg(not(unix))]
    {
        let _ = metadata;
        None
    }
}

/// The bytes of an OS string: the raw bytes on Unix, the UTF-8 of its lossy form on Windows. Only
/// ever hashed, never turned back into a name.
pub(crate) fn os_str_bytes(value: &OsStr) -> std::borrow::Cow<'_, [u8]> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        std::borrow::Cow::Borrowed(value.as_bytes())
    }
    #[cfg(not(unix))]
    match value.to_string_lossy() {
        std::borrow::Cow::Borrowed(text) => std::borrow::Cow::Borrowed(text.as_bytes()),
        std::borrow::Cow::Owned(text) => std::borrow::Cow::Owned(text.into_bytes()),
    }
}

#[cfg(windows)]
pub(crate) use inert_socket::{RelayUnixStream as UnixStream, UnixListener};
#[cfg(unix)]
pub(crate) use std::os::unix::net::{UnixListener, UnixStream};

/// A Unix-domain socket where `std` has none: nothing can be bound or connected, so a tensor group
/// across processes is refused by name on Windows.
#[cfg(windows)]
#[allow(dead_code)]
mod inert_socket {
    use std::io::{self, Read, Write};
    use std::net::Shutdown;
    use std::path::Path;
    use std::time::Duration;

    fn unsupported<T>() -> io::Result<T> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Unix-domain sockets are not available on Windows",
        ))
    }

    #[derive(Debug)]
    pub(crate) struct RelayUnixStream(());
    #[derive(Debug)]
    pub(crate) struct UnixListener(());

    impl UnixListener {
        pub(crate) fn bind(_path: impl AsRef<Path>) -> io::Result<Self> {
            unsupported()
        }
        pub(crate) fn accept(&self) -> io::Result<(RelayUnixStream, ())> {
            unsupported()
        }
        pub(crate) fn set_nonblocking(&self, _nonblocking: bool) -> io::Result<()> {
            unsupported()
        }
        pub(crate) fn incoming(&self) -> std::iter::Empty<io::Result<RelayUnixStream>> {
            std::iter::empty()
        }
    }

    impl RelayUnixStream {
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
    impl Drop for RelayUnixStream {
        fn drop(&mut self) {}
    }

    impl Read for RelayUnixStream {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            unsupported()
        }
    }
    impl Read for &RelayUnixStream {
        fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
            unsupported()
        }
    }
    impl Write for RelayUnixStream {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            unsupported()
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    impl Write for &RelayUnixStream {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            unsupported()
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
}
