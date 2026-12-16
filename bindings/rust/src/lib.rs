//! Minimal safe Rust wrapper for libjepa model load, config, and free via C ABI.

use std::ffi::{CStr, CString};
use std::fmt;
use std::path::Path;
use std::ptr::{self, NonNull};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub image_size: u32,
    pub patch_size: u32,
    pub dim: u32,
    pub depth: u32,
    pub heads: u32,
    pub cls: u32,
    pub action_dim: u32,
    pub history: u32,
    pub pred_depth: u32,
    pub pred_heads: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub code: i32,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "jepa error ({}): {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

mod ffi {
    use std::ffi::{c_char, c_int};
    use std::marker::{PhantomData, PhantomPinned};

    use super::Config;

    #[repr(C)]
    pub struct jepa_model {
        _data: (),
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    extern "C" {
        pub fn jepa_error() -> *const c_char;
        pub fn jepa_model_load(path: *const c_char, out: *mut *mut jepa_model) -> c_int;
        pub fn jepa_model_free(model: *mut jepa_model);
        pub fn jepa_model_config(model: *const jepa_model) -> Config;
    }
}

fn last_error() -> String {
    let ptr = unsafe { ffi::jepa_error() };
    if ptr.is_null() {
        return "unknown jepa error".to_string();
    }
    let msg = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    if msg.is_empty() {
        "unknown jepa error".to_string()
    } else {
        msg.into_owned()
    }
}

#[cfg(unix)]
fn path_to_cstring(path: &Path) -> Result<CString, Error> {
    use std::os::unix::ffi::OsStrExt;
    CString::new(path.as_os_str().as_bytes()).map_err(|_| Error {
        code: -1,
        message: "model path contains interior NUL byte".to_string(),
    })
}

#[cfg(not(unix))]
fn path_to_cstring(path: &Path) -> Result<CString, Error> {
    let s = path.to_str().ok_or_else(|| Error {
        code: -1,
        message: "model path is not valid UTF-8".to_string(),
    })?;
    CString::new(s.as_bytes()).map_err(|_| Error {
        code: -1,
        message: "model path contains interior NUL byte".to_string(),
    })
}

pub struct Model {
    ptr: NonNull<ffi::jepa_model>,
}

// Safety: a loaded jepa_model owns immutable weights and metadata.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let c_path = path_to_cstring(path.as_ref())?;
        let mut raw: *mut ffi::jepa_model = ptr::null_mut();
        let rc = unsafe { ffi::jepa_model_load(c_path.as_ptr(), &mut raw) };
        if rc != 0 {
            let message = last_error();
            if !raw.is_null() {
                unsafe { ffi::jepa_model_free(raw) };
            }
            return Err(Error {
                code: rc as i32,
                message,
            });
        }
        let ptr = NonNull::new(raw).ok_or_else(|| Error {
            code: -1,
            message: last_error(),
        })?;
        Ok(Self { ptr })
    }

    pub fn config(&self) -> Config {
        unsafe { ffi::jepa_model_config(self.ptr.as_ptr()) }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::jepa_model_free(self.ptr.as_ptr()) };
    }
}
