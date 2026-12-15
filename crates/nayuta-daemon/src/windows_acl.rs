//! Windows Named Pipe security descriptor for AppContainer / UWP compatibility.
//!
//! Windows 10/11 apps such as Notepad, Edge, Settings, and Windows Terminal run inside
//! AppContainer sandboxes. A default Named Pipe created by a desktop process rejects those
//! clients with `ERROR_ACCESS_DENIED`. Granting R/W to `ALL APPLICATION PACKAGES` (`AC`,
//! `S-1-15-2-1`) and `ALL RESTRICTED APPLICATION PACKAGES` (`S-1-15-2-2`) plus a Low Mandatory
//! Integrity label (`S:(ML;;NW;;;LW)`) lets every desktop and sandboxed app talk to
//! `nayuta-daemon`.
//!
//! # Why the owning user's SID is spelled out
//!
//! The DACL below starts with `OW` (Owner Rights, `S-1-3-4`), which resolves to whatever SID owns
//! the pipe. A process started by the elevated installer creates objects owned by
//! `BUILTIN\Administrators`, and a non-elevated client carries that group as a *deny-only* SID, so
//! an allow ACE for `Administrators` does not match: every non-elevated frontend gets
//! `ERROR_ACCESS_DENIED` (`os error 5`) while the daemon looks healthy. Adding the current user's
//! own SID keeps the pipe reachable whether the daemon ended up elevated or not.

/// Full SDDL with DACL + Low Mandatory Integrity label (`ML;;NW;;;LW`).
///
/// This is the reference form without the owning user's SID; the pipe is actually created with
/// [`pipe_sddl_for_user`], which appends it.
pub const APPCONTAINER_PIPE_SDDL: &str =
    "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;OW)(A;;GRGW;;;AC)(A;;GRGW;;;S-1-15-2-2)S:(ML;;NW;;;LW)";

/// Fallback DACL-only SDDL (used if setting a SACL is ever denied by local policy).
pub const APPCONTAINER_PIPE_SDDL_DACL_ONLY: &str =
    "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;OW)(A;;GRGW;;;AC)(A;;GRGW;;;S-1-15-2-2)";

/// ACEs every pipe needs before the owner-specific grant.
const PIPE_DACL_PREFIX: &str = "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;OW)";

/// AppContainer ACEs (`ALL APPLICATION PACKAGES` / `ALL RESTRICTED APPLICATION PACKAGES`).
const PIPE_DACL_APPCONTAINER: &str = "(A;;GRGW;;;AC)(A;;GRGW;;;S-1-15-2-2)";

/// Low Mandatory Integrity label.
const PIPE_LABEL: &str = "S:(ML;;NW;;;LW)";

/// DACL that grants `user_sid` the same access as the pipe owner.
///
/// `None` reproduces [`APPCONTAINER_PIPE_SDDL_DACL_ONLY`].
pub fn pipe_dacl_for_user(user_sid: Option<&str>) -> String {
    let mut sddl = String::from(PIPE_DACL_PREFIX);
    if let Some(sid) = user_sid {
        sddl.push_str("(A;;GA;;;");
        sddl.push_str(sid);
        sddl.push(')');
    }
    sddl.push_str(PIPE_DACL_APPCONTAINER);
    sddl
}

/// DACL + Low Mandatory Integrity label that grants `user_sid` the same access as the owner.
///
/// `None` reproduces [`APPCONTAINER_PIPE_SDDL`].
pub fn pipe_sddl_for_user(user_sid: Option<&str>) -> String {
    let mut sddl = pipe_dacl_for_user(user_sid);
    sddl.push_str(PIPE_LABEL);
    sddl
}

#[cfg(windows)]
pub fn appcontainer_security_descriptor(
) -> std::io::Result<interprocess::os::windows::security_descriptor::SecurityDescriptor> {
    let user_sid = match current_user_sid() {
        Ok(sid) => Some(sid),
        Err(error) => {
            tracing::warn!(
                error = %error,
                "cannot resolve the current user SID; the pipe DACL keeps Owner Rights only, which \
                 a non-elevated client cannot use when the daemon runs elevated"
            );
            None
        }
    };
    match deserialize(&pipe_sddl_for_user(user_sid.as_deref())) {
        Ok(sd) => Ok(sd),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed to build SACL security descriptor; falling back to DACL-only AppContainer ACL"
            );
            deserialize(&pipe_dacl_for_user(user_sid.as_deref()))
        }
    }
}

#[cfg(windows)]
fn deserialize(
    sddl: &str,
) -> std::io::Result<interprocess::os::windows::security_descriptor::SecurityDescriptor> {
    use interprocess::os::windows::security_descriptor::SecurityDescriptor;
    use widestring::U16CString;

    let wide = U16CString::from_str(sddl)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "SDDL contains a NUL"))?;
    SecurityDescriptor::deserialize(&wide)
}

/// SID (`S-1-5-21-...`) of the user this process runs as.
#[cfg(windows)]
fn current_user_sid() -> std::io::Result<String> {
    use widestring::U16CStr;
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree, HANDLE};
    use windows_sys::Win32::Security::Authorization::ConvertSidToStringSidW;
    use windows_sys::Win32::Security::{GetTokenInformation, TokenUser, TOKEN_QUERY, TOKEN_USER};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    /// Closes the token handle when the function returns.
    struct Token(HANDLE);

    impl Drop for Token {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }

    let mut token: HANDLE = std::ptr::null_mut();
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let token = Token(token);

    // `TOKEN_USER` starts with a pointer, so the buffer must be pointer-aligned.
    let mut needed = 0u32;
    unsafe {
        GetTokenInformation(
            token.0,
            TokenUser,
            std::ptr::null_mut(),
            0,
            &mut needed,
        )
    };
    if needed == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut buffer = vec![0usize; (needed as usize).div_ceil(std::mem::size_of::<usize>())];
    if unsafe {
        GetTokenInformation(
            token.0,
            TokenUser,
            buffer.as_mut_ptr().cast(),
            needed,
            &mut needed,
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    let user = unsafe { &*buffer.as_ptr().cast::<TOKEN_USER>() };

    let mut string_sid = std::ptr::null_mut();
    if unsafe { ConvertSidToStringSidW(user.User.Sid, &mut string_sid) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let sid = unsafe { U16CStr::from_ptr_str(string_sid) }.to_string();
    unsafe { LocalFree(string_sid.cast()) };
    sid.map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "SID is not UTF-16"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sddl_grants_appcontainer_and_low_integrity() {
        assert!(APPCONTAINER_PIPE_SDDL.contains("(A;;GA;;;OW)"));
        assert!(APPCONTAINER_PIPE_SDDL.contains("(A;;GRGW;;;AC)"));
        assert!(APPCONTAINER_PIPE_SDDL.contains("(A;;GRGW;;;S-1-15-2-2)"));
        assert!(APPCONTAINER_PIPE_SDDL.contains("S:(ML;;NW;;;LW)"));
        assert!(!APPCONTAINER_PIPE_SDDL_DACL_ONLY.contains("S:("));
    }

    #[test]
    fn no_user_sid_reproduces_the_reference_sddl() {
        assert_eq!(pipe_sddl_for_user(None), APPCONTAINER_PIPE_SDDL);
        assert_eq!(pipe_dacl_for_user(None), APPCONTAINER_PIPE_SDDL_DACL_ONLY);
    }

    #[test]
    fn user_sid_is_granted_next_to_owner_rights() {
        let sddl = pipe_sddl_for_user(Some("S-1-5-21-1-2-3-1001"));
        assert!(sddl.contains("(A;;GA;;;OW)(A;;GA;;;S-1-5-21-1-2-3-1001)"));
        assert!(sddl.contains("(A;;GRGW;;;AC)"));
        assert!(sddl.ends_with("S:(ML;;NW;;;LW)"));
        assert!(!pipe_dacl_for_user(Some("S-1-5-21-1-2-3-1001")).contains("S:("));
    }
}
