//! Safe Rust wrapper for the libjepa C ABI (`include/jepa.h`).

use std::ffi::{c_int, CStr, CString};
use std::fmt;
use std::path::Path;
use std::ptr::{self, NonNull};

/// Validated model hyperparameters reported by `jepa_model_config`.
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

/// Error returned by libjepa or by Rust-side input validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub code: i32,
    pub message: String,
}

impl Error {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: -1,
            message: message.into(),
        }
    }

    fn from_ffi(rc: c_int) -> Self {
        Self {
            code: rc,
            message: last_error(),
        }
    }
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

    #[repr(C)]
    pub struct jepa_context {
        _data: (),
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct jepa_input {
        pub data: *const f32,
        pub size: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct jepa_output {
        pub data: *mut f32,
        pub size: usize,
    }

    extern "C" {
        pub fn jepa_abi_version() -> u32;
        pub fn jepa_error() -> *const c_char;
        pub fn jepa_model_load(path: *const c_char, out: *mut *mut jepa_model) -> c_int;
        pub fn jepa_model_free(model: *mut jepa_model);
        pub fn jepa_model_config(model: *const jepa_model) -> Config;
        pub fn jepa_model_frames(model: *const jepa_model) -> u32;

        pub fn jepa_context_create(
            model: *const jepa_model,
            device: *const c_char,
            threads: c_int,
            out: *mut *mut jepa_context,
        ) -> c_int;
        pub fn jepa_context_free(ctx: *mut jepa_context);

        pub fn jepa_encode(
            ctx: *mut jepa_context,
            pixels: jepa_input,
            states: jepa_output,
        ) -> c_int;
        pub fn jepa_rollout(
            ctx: *mut jepa_context,
            states: jepa_input,
            actions: jepa_input,
            trajectory: jepa_output,
        ) -> c_int;
        pub fn jepa_score(
            ctx: *mut jepa_context,
            states: jepa_input,
            past: jepa_input,
            candidates: jepa_input,
            goal: jepa_input,
            costs: jepa_output,
        ) -> c_int;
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
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| Error::invalid("model path contains interior NUL byte"))
}

#[cfg(not(unix))]
fn path_to_cstring(path: &Path) -> Result<CString, Error> {
    let s = path
        .to_str()
        .ok_or_else(|| Error::invalid("model path is not valid UTF-8"))?;
    CString::new(s.as_bytes()).map_err(|_| Error::invalid("model path contains interior NUL byte"))
}

fn to_input(slice: &[f32]) -> ffi::jepa_input {
    ffi::jepa_input {
        data: if slice.is_empty() {
            ptr::null()
        } else {
            slice.as_ptr()
        },
        size: slice.len(),
    }
}

fn to_output(slice: &mut [f32]) -> ffi::jepa_output {
    ffi::jepa_output {
        data: if slice.is_empty() {
            ptr::null_mut()
        } else {
            slice.as_mut_ptr()
        },
        size: slice.len(),
    }
}

fn u32_to_usize(value: u32, what: &str) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| Error::invalid(format!("{what} overflows usize")))
}

fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, Error> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid(format!("size overflow computing {what}")))
}

fn encode_output_len(cfg: Config, frames: u32, pixels_len: usize) -> Result<usize, Error> {
    let frames = u32_to_usize(frames, "frames")?;
    let image_size = u32_to_usize(cfg.image_size, "image_size")?;
    let dim = u32_to_usize(cfg.dim, "dim")?;
    if frames == 0 || image_size == 0 || dim == 0 {
        return Err(Error::invalid("invalid model encoder dimensions"));
    }
    let hw = checked_mul(image_size, image_size, "image area")?;
    let chw = checked_mul(3, hw, "frame elements")?;
    let sample_elems = checked_mul(frames, chw, "clip elements")?;
    if pixels_len == 0 || !pixels_len.is_multiple_of(sample_elems) {
        return Err(Error::invalid(format!(
            "pixels length {pixels_len} must be a positive multiple of {sample_elems} (3 * {frames} * {image_size} * {image_size})"
        )));
    }
    let batch = pixels_len / sample_elems;
    checked_mul(batch, dim, "encoded states size")
}

fn validate_history(cfg: Config, states_len: usize) -> Result<usize, Error> {
    let action_dim = u32_to_usize(cfg.action_dim, "action_dim")?;
    let max_history = u32_to_usize(cfg.history, "history")?;
    if action_dim == 0 || max_history == 0 {
        return Err(Error::invalid("model has no predictor"));
    }
    let dim = u32_to_usize(cfg.dim, "dim")?;
    if dim == 0 {
        return Err(Error::invalid("invalid model state dim"));
    }
    if states_len == 0 || !states_len.is_multiple_of(dim) {
        return Err(Error::invalid(format!(
            "states length {states_len} must be a positive multiple of dim {dim}"
        )));
    }
    let h = states_len / dim;
    if h > max_history {
        return Err(Error::invalid(format!(
            "history length {h} exceeds model maximum {max_history}"
        )));
    }
    Ok(h)
}

fn rollout_output_len(cfg: Config, states_len: usize, actions_len: usize) -> Result<usize, Error> {
    let h = validate_history(cfg, states_len)?;
    let dim = u32_to_usize(cfg.dim, "dim")?;
    let action_dim = u32_to_usize(cfg.action_dim, "action_dim")?;
    if !actions_len.is_multiple_of(action_dim) {
        return Err(Error::invalid(format!(
            "actions length {actions_len} must be a multiple of action_dim {action_dim}"
        )));
    }
    let n_actions = actions_len / action_dim;
    if n_actions < h {
        return Err(Error::invalid(format!(
            "actions count {n_actions} must be at least history length {h} (H - 1 + K with K >= 1)"
        )));
    }
    let out_steps = n_actions
        .checked_add(1)
        .ok_or_else(|| Error::invalid("size overflow computing rollout length"))?;
    checked_mul(out_steps, dim, "rollout trajectory size")
}

fn validate_score_inputs(
    cfg: Config,
    states_len: usize,
    past_len: usize,
    candidates_len: usize,
    goal_len: usize,
    num_candidates: usize,
) -> Result<(), Error> {
    let h = validate_history(cfg, states_len)?;
    let dim = u32_to_usize(cfg.dim, "dim")?;
    let action_dim = u32_to_usize(cfg.action_dim, "action_dim")?;
    let expected_past = checked_mul(h - 1, action_dim, "past actions size")?;
    if past_len != expected_past {
        return Err(Error::invalid(format!(
            "past actions length {past_len} does not match expected {expected_past} (({h} - 1) * {action_dim})"
        )));
    }
    if goal_len != dim {
        return Err(Error::invalid(format!(
            "goal length {goal_len} does not match model dim {dim}"
        )));
    }
    if num_candidates == 0 {
        return Err(Error::invalid("costs buffer must not be empty"));
    }
    let unit = checked_mul(num_candidates, action_dim, "candidate batch stride")?;
    if candidates_len == 0 || !candidates_len.is_multiple_of(unit) {
        return Err(Error::invalid(format!(
            "candidates length {candidates_len} must be a positive multiple of {unit} (num_candidates {num_candidates} * action_dim {action_dim})"
        )));
    }
    Ok(())
}

fn score_num_candidates(
    cfg: Config,
    states_len: usize,
    past_len: usize,
    candidates_len: usize,
    goal_len: usize,
    horizon: usize,
) -> Result<usize, Error> {
    let _h = validate_history(cfg, states_len)?;
    let action_dim = u32_to_usize(cfg.action_dim, "action_dim")?;
    if horizon == 0 {
        return Err(Error::invalid("horizon must be at least 1"));
    }
    let cand_stride = checked_mul(horizon, action_dim, "candidate sequence size")?;
    if candidates_len == 0 || !candidates_len.is_multiple_of(cand_stride) {
        return Err(Error::invalid(format!(
            "candidates length {candidates_len} must be a positive multiple of {cand_stride} (horizon {horizon} * action_dim {action_dim})"
        )));
    }
    let num_candidates = candidates_len / cand_stride;
    validate_score_inputs(
        cfg,
        states_len,
        past_len,
        candidates_len,
        goal_len,
        num_candidates,
    )?;
    Ok(num_candidates)
}

/// Loaded immutable JEPA GGUF model.
///
/// A `Model` owns validated weights and metadata and may be shared across multiple
/// [`Context`] instances. Rust lifetimes enforce that the `Model` outlives every
/// [`Context`] created from it.
pub struct Model {
    ptr: NonNull<ffi::jepa_model>,
}

// Safety: a loaded jepa_model owns immutable weights and metadata.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("config", &self.config())
            .field("frames", &self.frames())
            .finish()
    }
}

impl Model {
    /// Load a JEPA model from a GGUF file on disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let abi = unsafe { ffi::jepa_abi_version() };
        if abi != 1 {
            return Err(Error::invalid(format!("expected libjepa ABI 1, found {abi}")));
        }
        let c_path = path_to_cstring(path.as_ref())?;
        let mut raw: *mut ffi::jepa_model = ptr::null_mut();
        let rc = unsafe { ffi::jepa_model_load(c_path.as_ptr(), &mut raw) };
        if rc != 0 {
            let err = Error::from_ffi(rc);
            if !raw.is_null() {
                unsafe { ffi::jepa_model_free(raw) };
            }
            return Err(err);
        }
        let ptr = NonNull::new(raw).ok_or_else(|| Error::from_ffi(-1))?;
        Ok(Self { ptr })
    }

    /// Return the validated hyperparameters stored in this model.
    pub fn config(&self) -> Config {
        unsafe { ffi::jepa_model_config(self.ptr.as_ptr()) }
    }

    /// Return the number of input frames per encoded clip (`1` for image encoders).
    pub fn frames(&self) -> u32 {
        unsafe { ffi::jepa_model_frames(self.ptr.as_ptr()) }
    }

    /// Create an execution [`Context`] borrowing this model.
    pub fn context(&self, device: &str, threads: usize) -> Result<Context<'_>, Error> {
        Context::new(self, device, threads)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::jepa_model_free(self.ptr.as_ptr()) };
    }
}

/// Mutable execution context tied to the lifetime of a [`Model`].
///
/// Each context owns its backend state and executes one inference call at a time
/// (enforced statically via `&mut self`). The borrowed lifetime `'a` guarantees
/// the parent [`Model`] outlives this context:
///
/// ```compile_fail
/// use jepa::{Context, Model};
///
/// let ctx = {
///     let model = Model::load("model.gguf").unwrap();
///     Context::new(&model, "CPU", 1).unwrap()
/// };
/// drop(ctx);
/// ```
pub struct Context<'a> {
    ptr: NonNull<ffi::jepa_context>,
    model: &'a Model,
}

// Safety: a jepa_context owns its backend state and borrows an immutable Send + Sync
// Model. Mutable methods take &mut self and Sync is intentionally not implemented,
// so only one call can execute on a context at a time even if ownership moves across threads.
unsafe impl Send for Context<'_> {}

impl fmt::Debug for Context<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("config", &self.config())
            .field("frames", &self.frames())
            .finish()
    }
}

impl<'a> Context<'a> {
    /// Create a new execution context for `model` on `device` (e.g. `"CPU"`)
    /// with `threads` CPU worker threads.
    pub fn new(model: &'a Model, device: &str, threads: usize) -> Result<Self, Error> {
        if device.is_empty() {
            return Err(Error::invalid("device name must not be empty"));
        }
        let c_device = CString::new(device)
            .map_err(|_| Error::invalid("device name contains interior NUL byte"))?;
        if threads == 0 {
            return Err(Error::invalid("threads must be at least 1"));
        }
        let c_threads =
            c_int::try_from(threads).map_err(|_| Error::invalid("threads exceeds C int range"))?;

        let mut raw: *mut ffi::jepa_context = ptr::null_mut();
        let rc = unsafe {
            ffi::jepa_context_create(model.ptr.as_ptr(), c_device.as_ptr(), c_threads, &mut raw)
        };
        if rc != 0 {
            let err = Error::from_ffi(rc);
            if !raw.is_null() {
                unsafe { ffi::jepa_context_free(raw) };
            }
            return Err(err);
        }
        let ptr = NonNull::new(raw).ok_or_else(|| Error::from_ffi(-1))?;
        Ok(Self { ptr, model })
    }

    /// Return the borrowed [`Model`] backing this context.
    pub fn model(&self) -> &'a Model {
        self.model
    }

    /// Return the model configuration.
    pub fn config(&self) -> Config {
        self.model.config()
    }

    /// Return the number of input frames per encoded clip.
    pub fn frames(&self) -> u32 {
        self.model.frames()
    }

    /// Encode contiguous row-major normalized pixels `[B, 3, frames, image_size, image_size]`
    /// into `[B, dim]` latent states.
    pub fn encode(&mut self, pixels: &[f32]) -> Result<Vec<f32>, Error> {
        let out_len = encode_output_len(self.config(), self.frames(), pixels.len())?;
        let mut states = vec![0.0_f32; out_len];
        self.encode_into(pixels, &mut states)?;
        Ok(states)
    }

    /// Encode `pixels` (`[B, 3, frames, image_size, image_size]`) into caller-owned
    /// `states` (`[B, dim]`).
    pub fn encode_into(&mut self, pixels: &[f32], states: &mut [f32]) -> Result<(), Error> {
        let expected = encode_output_len(self.config(), self.frames(), pixels.len())?;
        if states.len() != expected {
            return Err(Error::invalid(format!(
                "states length {} does not match expected {expected}",
                states.len()
            )));
        }
        let rc =
            unsafe { ffi::jepa_encode(self.ptr.as_ptr(), to_input(pixels), to_output(states)) };
        if rc != 0 {
            return Err(Error::from_ffi(rc));
        }
        Ok(())
    }

    /// Roll out observed `states` (`[H, dim]`, `1 <= H <= history`) with `actions`
    /// (`[H - 1 + K, action_dim]`, `K >= 1`), returning the `[H + K, dim]` trajectory
    /// including the initial history.
    pub fn rollout(&mut self, states: &[f32], actions: &[f32]) -> Result<Vec<f32>, Error> {
        let out_len = rollout_output_len(self.config(), states.len(), actions.len())?;
        let mut trajectory = vec![0.0_f32; out_len];
        self.rollout_into(states, actions, &mut trajectory)?;
        Ok(trajectory)
    }

    /// Roll out `states` (`[H, dim]`) and `actions` (`[H - 1 + K, action_dim]`) into
    /// caller-owned `trajectory` (`[H + K, dim]`).
    pub fn rollout_into(
        &mut self,
        states: &[f32],
        actions: &[f32],
        trajectory: &mut [f32],
    ) -> Result<(), Error> {
        let expected = rollout_output_len(self.config(), states.len(), actions.len())?;
        if trajectory.len() != expected {
            return Err(Error::invalid(format!(
                "trajectory length {} does not match expected {expected}",
                trajectory.len()
            )));
        }
        let rc = unsafe {
            ffi::jepa_rollout(
                self.ptr.as_ptr(),
                to_input(states),
                to_input(actions),
                to_output(trajectory),
            )
        };
        if rc != 0 {
            return Err(Error::from_ffi(rc));
        }
        Ok(())
    }

    /// Score `candidates` (`[S, horizon, action_dim]`, `S >= 1`, `horizon >= 1`) from
    /// observed `states` (`[H, dim]`) and `past` actions (`[H - 1, action_dim]`, empty when `H == 1`)
    /// against `goal` (`[dim]`), returning `[S]` final squared distances.
    pub fn score(
        &mut self,
        states: &[f32],
        past: &[f32],
        candidates: &[f32],
        goal: &[f32],
        horizon: usize,
    ) -> Result<Vec<f32>, Error> {
        let num_candidates = score_num_candidates(
            self.config(),
            states.len(),
            past.len(),
            candidates.len(),
            goal.len(),
            horizon,
        )?;
        let mut costs = vec![0.0_f32; num_candidates];
        self.score_into(states, past, candidates, goal, &mut costs)?;
        Ok(costs)
    }

    /// Score `candidates` (`[S, K, action_dim]`, where `S = costs.len()`) into caller-owned
    /// `costs` (`[S]`).
    pub fn score_into(
        &mut self,
        states: &[f32],
        past: &[f32],
        candidates: &[f32],
        goal: &[f32],
        costs: &mut [f32],
    ) -> Result<(), Error> {
        validate_score_inputs(
            self.config(),
            states.len(),
            past.len(),
            candidates.len(),
            goal.len(),
            costs.len(),
        )?;
        let rc = unsafe {
            ffi::jepa_score(
                self.ptr.as_ptr(),
                to_input(states),
                to_input(past),
                to_input(candidates),
                to_input(goal),
                to_output(costs),
            )
        };
        if rc != 0 {
            return Err(Error::from_ffi(rc));
        }
        Ok(())
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        unsafe { ffi::jepa_context_free(self.ptr.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> Config {
        Config {
            image_size: 16,
            patch_size: 4,
            dim: 32,
            depth: 2,
            heads: 4,
            cls: 1,
            action_dim: 2,
            history: 3,
            pred_depth: 2,
            pred_heads: 2,
        }
    }

    #[test]
    fn encode_shape_validation() {
        let cfg = sample_config();
        assert_eq!(encode_output_len(cfg, 1, 4 * 3 * 16 * 16).unwrap(), 4 * 32);
        assert_eq!(
            encode_output_len(cfg, 4, 2 * 3 * 4 * 16 * 16).unwrap(),
            2 * 32
        );
        assert!(encode_output_len(cfg, 0, 3 * 16 * 16).is_err());
        assert!(encode_output_len(cfg, 1, 0).is_err());
        assert!(encode_output_len(cfg, 1, 3 * 16 * 16 - 1).is_err());
        assert!(encode_output_len(cfg, 4, 3 * 16 * 16).is_err());
    }

    #[test]
    fn rollout_shape_validation() {
        let cfg = sample_config();
        assert_eq!(rollout_output_len(cfg, 3 * 32, 10 * 2).unwrap(), 11 * 32);
        assert_eq!(rollout_output_len(cfg, 32, 8 * 2).unwrap(), 9 * 32);
        assert!(rollout_output_len(cfg, 0, 2).is_err());
        assert!(rollout_output_len(cfg, 31, 2).is_err());
        assert!(rollout_output_len(cfg, 4 * 32, 10 * 2).is_err());
        assert!(rollout_output_len(cfg, 3 * 32, 2 * 2).is_err());
        assert!(rollout_output_len(cfg, 3 * 32, 3 * 2 + 1).is_err());

        let mut encoder_only = cfg;
        encoder_only.action_dim = 0;
        encoder_only.history = 0;
        assert!(rollout_output_len(encoder_only, 32, 2).is_err());
    }

    #[test]
    fn score_shape_validation() {
        let cfg = sample_config();
        assert_eq!(
            score_num_candidates(cfg, 3 * 32, 2 * 2, 5 * 8 * 2, 32, 8).unwrap(),
            5
        );
        assert_eq!(
            score_num_candidates(cfg, 32, 0, 5 * 8 * 2, 32, 8).unwrap(),
            5
        );
        assert!(score_num_candidates(cfg, 3 * 32, 0, 5 * 8 * 2, 32, 8).is_err());
        assert!(score_num_candidates(cfg, 32, 2, 5 * 8 * 2, 32, 8).is_err());
        assert!(score_num_candidates(cfg, 3 * 32, 2 * 2, 5 * 8 * 2, 31, 8).is_err());
        assert!(score_num_candidates(cfg, 3 * 32, 2 * 2, 5 * 8 * 2, 32, 0).is_err());
        assert!(score_num_candidates(cfg, 3 * 32, 2 * 2, 0, 32, 8).is_err());
        assert!(score_num_candidates(cfg, 3 * 32, 2 * 2, 5 * 8 * 2 - 1, 32, 8).is_err());
        assert!(validate_score_inputs(cfg, 3 * 32, 2 * 2, 5 * 8 * 2, 32, 0).is_err());
        assert!(validate_score_inputs(cfg, 3 * 32, 2 * 2, 5 * 8 * 2, 32, 7).is_err());
    }

    #[test]
    fn size_overflow_rejected() {
        let mut cfg = sample_config();
        cfg.image_size = u32::MAX;
        assert!(encode_output_len(cfg, u32::MAX, 3).is_err());
        assert!(checked_mul(usize::MAX, 2, "test").is_err());
    }
}
