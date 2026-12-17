//! Endpoint discovery and the `interprocess::local_socket` name conversion.
//!
//! Endpoints are plain strings: an absolute filesystem path on Unix (Unix domain socket) and a
//! `\\.\pipe\...` name on Windows (named pipe). [`default_endpoint`] mirrors
//! `docs/ARCHITECTURE.md` §4 and honours `NAYUTA_SOCKET_PATH`.

use std::io;

/// Environment variable that overrides the endpoint (tests, headless E2E).
pub const SOCKET_ENV: &str = "NAYUTA_SOCKET_PATH";

/// Endpoint to use when the caller has no explicit one.
///
/// * Linux: `$XDG_RUNTIME_DIR/nayuta/daemon.sock`, else `/tmp/nayuta-<uid>/daemon.sock`.
/// * macOS: `$TMPDIR/nayuta-<uid>/daemon.sock`, else `/tmp/nayuta-<uid>/daemon.sock` when that
///   path would not fit in `sockaddr_un.sun_path`.
/// * Windows: `\\.\pipe\nayuta-daemon-<user>`.
///
/// `NAYUTA_SOCKET_PATH` wins everywhere when it is set and non-empty.
pub fn default_endpoint() -> String {
    if let Some(endpoint) = env_endpoint() {
        return endpoint;
    }
    platform_endpoint()
}

/// The endpoint from [`SOCKET_ENV`], when set to a non-empty value.
pub fn env_endpoint() -> Option<String> {
    let value = std::env::var_os(SOCKET_ENV)?;
    let value = value.to_string_lossy().trim().to_string();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

/// The endpoint from [`SOCKET_ENV`], falling back to [`default_endpoint`].
pub fn endpoint_from_env_or_default() -> String {
    default_endpoint()
}

/// Longest path accepted for a Unix domain socket on macOS.
///
/// `sockaddr_un.sun_path` is 104 bytes *including* the NUL terminator, so a path of 100 bytes or
/// more leaves no room for the daemon's shorter fallback and would fail `bind` with `EINVAL`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const MACOS_SOCKET_PATH_MAX: usize = 100;

/// macOS socket path, shortened when `$TMPDIR` is too long for `sockaddr_un`.
///
/// macOS hands every process a per-user `$TMPDIR` such as `/var/folders/xx/yyyy…/T/`, which is
/// long enough that `$TMPDIR/nayuta-<uid>/daemon.sock` overflows `sun_path` in some environments.
/// In that case fall back to `/tmp/nayuta-<uid>/daemon.sock`, which is always short and whose
/// `0700` directory the daemon's `bind` already creates.
///
/// Compiled on every platform so the rule is unit-tested on Linux.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn macos_socket_path(tmp: Option<&std::ffi::OsStr>, uid: u32) -> String {
    let fallback = format!("/tmp/nayuta-{uid}/daemon.sock");
    let Some(tmp) = tmp else {
        return fallback;
    };
    if tmp.is_empty() {
        return fallback;
    }
    // Always join with `/` rather than `PathBuf::push` so this macOS path helper and its unit
    // tests behave identically even when the test suite runs on Windows.
    let base = tmp.to_string_lossy();
    let trimmed = base.trim_end_matches('/');
    let candidate = format!("{trimmed}/nayuta-{uid}/daemon.sock");
    if candidate.len() < MACOS_SOCKET_PATH_MAX {
        candidate
    } else {
        fallback
    }
}

#[cfg(unix)]
fn platform_endpoint() -> String {
    let uid = unsafe { libc::getuid() };
    #[cfg(target_os = "linux")]
    {
        use std::path::PathBuf;

        if let Some(runtime) = std::env::var_os("XDG_RUNTIME_DIR") {
            if !runtime.is_empty() {
                let mut path = PathBuf::from(runtime);
                path.push("nayuta");
                path.push("daemon.sock");
                return path.to_string_lossy().into_owned();
            }
        }
        PathBuf::from(format!("/tmp/nayuta-{uid}/daemon.sock"))
            .to_string_lossy()
            .into_owned()
    }
    #[cfg(target_os = "macos")]
    {
        macos_socket_path(std::env::var_os("TMPDIR").as_deref(), uid)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = uid;
        std::path::PathBuf::from(format!("/tmp/nayuta-{}/daemon.sock", std::process::id()))
            .to_string_lossy()
            .into_owned()
    }
}

#[cfg(not(unix))]
fn platform_endpoint() -> String {
    let user = std::env::var("USERNAME")
        .or_else(|_| std::env::var("USER"))
        .unwrap_or_else(|_| "default".to_string());
    format!(r"\\.\pipe\nayuta-daemon-{user}")
}

/// Converts an endpoint string into a local socket [`Name`](interprocess::local_socket::Name).
#[cfg(unix)]
pub fn to_name(endpoint: &str) -> io::Result<interprocess::local_socket::Name<'_>> {
    use interprocess::local_socket::{GenericFilePath, ToFsName};
    endpoint.to_fs_name::<GenericFilePath>()
}

/// Converts an endpoint string into a local socket [`Name`](interprocess::local_socket::Name).
#[cfg(not(unix))]
pub fn to_name(endpoint: &str) -> io::Result<interprocess::local_socket::Name<'_>> {
    use interprocess::local_socket::{GenericNamespaced, ToNsName};
    let name = endpoint.strip_prefix(r"\\.\pipe\").unwrap_or(endpoint);
    name.to_ns_name::<GenericNamespaced>()
}

/// Parent directory the daemon must create (with `0700` permissions) before binding, if any.
#[cfg(unix)]
pub fn endpoint_parent_dir(endpoint: &str) -> Option<std::path::PathBuf> {
    std::path::Path::new(endpoint).parent().map(|p| p.to_path_buf())
}

/// Named pipes on Windows do not have a filesystem parent directory.
#[cfg(not(unix))]
pub fn endpoint_parent_dir(_endpoint: &str) -> Option<std::path::PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_endpoint_is_absolute_or_a_pipe_name() {
        let endpoint = default_endpoint();
        assert!(!endpoint.is_empty());
        #[cfg(unix)]
        {
            assert!(endpoint.starts_with('/'), "not absolute: {endpoint}");
            assert!(endpoint.ends_with("daemon.sock"));
        }
        #[cfg(not(unix))]
        {
            assert!(endpoint.starts_with(r"\\.\pipe\"));
        }
    }

    #[test]
    fn name_conversion_accepts_the_default_endpoint() {
        let endpoint = default_endpoint();
        assert!(to_name(&endpoint).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn parent_dir_is_the_nayuta_directory() {
        let parent = endpoint_parent_dir("/run/user/1000/nayuta/daemon.sock").unwrap();
        assert_eq!(parent, std::path::Path::new("/run/user/1000/nayuta"));
    }

    #[test]
    fn macos_socket_path_uses_a_short_tmpdir() {
        // macOS puts its socket under `$TMPDIR/nayuta-<uid>/daemon.sock`.
        assert_eq!(
            macos_socket_path(Some(std::ffi::OsStr::new("/var/folders/ab/cdef/T/")), 501),
            "/var/folders/ab/cdef/T/nayuta-501/daemon.sock"
        );
    }

    #[test]
    fn macos_socket_path_ignores_an_absent_or_empty_tmpdir() {
        assert_eq!(macos_socket_path(None, 501), "/tmp/nayuta-501/daemon.sock");
        assert_eq!(
            macos_socket_path(Some(std::ffi::OsStr::new("")), 501),
            "/tmp/nayuta-501/daemon.sock"
        );
    }

    #[test]
    fn macos_socket_path_falls_back_when_the_path_does_not_fit() {
        // `sockaddr_un.sun_path` is 104 bytes including the NUL, so 100 bytes is the guard. The
        // path is `<head>/nayuta-<uid>/daemon.sock`; only `head` varies with `$TMPDIR`.
        let tail = "/nayuta-501/daemon.sock";
        let head_for =
            |total: usize| format!("/var/folders/t{}", "a".repeat(total - tail.len() - 14));

        let fits = head_for(99);
        let kept = macos_socket_path(Some(std::ffi::OsStr::new(&fits)), 501);
        assert_eq!(kept, format!("{fits}{tail}"));
        assert_eq!(kept.len(), 99);

        for total in [100, 180] {
            let too_long = head_for(total);
            let fallen = macos_socket_path(Some(std::ffi::OsStr::new(&too_long)), 501);
            assert_eq!(fallen, "/tmp/nayuta-501/daemon.sock");
            assert!(fallen.len() < MACOS_SOCKET_PATH_MAX);
        }
    }
}
