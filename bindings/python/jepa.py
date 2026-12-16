"""Minimal ctypes + NumPy bindings for the libjepa C API (include/jepa.h)."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "Config",
    "Context",
    "JepaError",
    "Model",
    "Plan",
    "load",
]

_FLOAT_PTR = ctypes.POINTER(ctypes.c_float)


class _JepaConfig(ctypes.Structure):
    _fields_ = [
        ("image_size", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("depth", ctypes.c_uint32),
        ("heads", ctypes.c_uint32),
        ("cls", ctypes.c_uint32),
        ("action_dim", ctypes.c_uint32),
        ("history", ctypes.c_uint32),
        ("pred_depth", ctypes.c_uint32),
        ("pred_heads", ctypes.c_uint32),
    ]


class _JepaPlanParams(ctypes.Structure):
    _fields_ = [
        ("method", ctypes.c_int),
        ("horizon", ctypes.c_uint32),
        ("samples", ctypes.c_uint32),
        ("iterations", ctypes.c_uint32),
        ("elites", ctypes.c_uint32),
        ("init_std", ctypes.c_float),
        ("min_std", ctypes.c_float),
        ("momentum", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("action_min", ctypes.c_float),
        ("action_max", ctypes.c_float),
        ("seed", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class Plan:
    method: str = "cem"
    horizon: int = 1
    samples: int = 128
    iterations: int = 6
    elites: int = 16
    init_std: float = 1.0
    min_std: float = 0.01
    momentum: float = 0.1
    temperature: float = 0.1
    action_min: float = 0.0
    action_max: float = 0.0
    seed: int = 0

    def _raw(self):
        if self.method not in ("cem", "mppi"):
            raise ValueError("method must be cem or mppi")
        for name in ("horizon", "samples", "iterations", "elites"):
            if not 0 < getattr(self, name) < 2**32:
                raise ValueError(f"invalid {name}")
        if not 0 <= self.seed < 2**64:
            raise ValueError("invalid seed")
        return _JepaPlanParams(**(vars(self) | {"method": int(self.method == "mppi")}))


class _Hierarchy(ctypes.Structure):
    _fields_ = [(k, ctypes.c_uint32) for k in ("level", "lower_dim", "stride", "window")]


class _JepaInput(ctypes.Structure):
    _fields_ = [
        ("data", _FLOAT_PTR),
        ("size", ctypes.c_size_t),
    ]


class _JepaOutput(ctypes.Structure):
    _fields_ = [
        ("data", _FLOAT_PTR),
        ("size", ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class Config:
    image_size: int
    patch_size: int
    dim: int
    depth: int
    heads: int
    cls: int
    action_dim: int
    history: int
    pred_depth: int
    pred_heads: int

    @classmethod
    def _from_raw(cls, raw: _JepaConfig) -> Config:
        return cls(
            image_size=int(raw.image_size),
            patch_size=int(raw.patch_size),
            dim=int(raw.dim),
            depth=int(raw.depth),
            heads=int(raw.heads),
            cls=int(raw.cls),
            action_dim=int(raw.action_dim),
            history=int(raw.history),
            pred_depth=int(raw.pred_depth),
            pred_heads=int(raw.pred_heads),
        )


class JepaError(RuntimeError):
    """Error returned by libjepa."""

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"jepa error ({code}): {message}")


def _platform_lib_names() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libjepa.dylib",)
    if sys.platform == "win32":
        return ("jepa.dll", "libjepa.dll")
    return ("libjepa.so",)


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.jepa_abi_version.argtypes = []
    lib.jepa_abi_version.restype = ctypes.c_uint32
    abi = lib.jepa_abi_version()
    if abi != 1:
        raise RuntimeError(f"expected libjepa ABI 1, found {abi}")

    lib.jepa_error.argtypes = []
    lib.jepa_error.restype = ctypes.c_char_p

    lib.jepa_model_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.jepa_model_load.restype = ctypes.c_int

    lib.jepa_model_free.argtypes = [ctypes.c_void_p]
    lib.jepa_model_free.restype = None

    lib.jepa_model_config.argtypes = [ctypes.c_void_p]
    lib.jepa_model_config.restype = _JepaConfig
    lib.jepa_model_hierarchy.argtypes = [ctypes.c_void_p]
    lib.jepa_model_hierarchy.restype = _Hierarchy
    for fn in (lib.jepa_compress_states, lib.jepa_compress_actions, lib.jepa_embed_actions):
        fn.argtypes = [ctypes.c_void_p, _JepaInput, _JepaOutput]
        fn.restype = ctypes.c_int
    lib.jepa_model_frames.argtypes = [ctypes.c_void_p]
    lib.jepa_model_frames.restype = ctypes.c_uint32

    lib.jepa_context_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jepa_context_create.restype = ctypes.c_int

    lib.jepa_context_free.argtypes = [ctypes.c_void_p]
    lib.jepa_context_free.restype = None

    lib.jepa_encode.argtypes = [ctypes.c_void_p, _JepaInput, _JepaOutput]
    lib.jepa_encode.restype = ctypes.c_int

    lib.jepa_rollout.argtypes = [ctypes.c_void_p, _JepaInput, _JepaInput, _JepaOutput]
    lib.jepa_rollout.restype = ctypes.c_int

    lib.jepa_score.argtypes = [
        ctypes.c_void_p,
        _JepaInput,
        _JepaInput,
        _JepaInput,
        _JepaInput,
        _JepaOutput,
    ]
    lib.jepa_score.restype = ctypes.c_int
    lib.jepa_plan_error.argtypes = []
    lib.jepa_plan_error.restype = ctypes.c_char_p
    lib.jepa_plan.argtypes = [
        ctypes.c_void_p,
        _JepaInput,
        _JepaInput,
        _JepaInput,
        ctypes.POINTER(_JepaPlanParams),
        _JepaOutput,
    ]
    lib.jepa_plan.restype = ctypes.c_int
    lib.jepa_model_tokens.argtypes = [ctypes.c_void_p]
    lib.jepa_model_tokens.restype = ctypes.c_uint32
    lib.jepa_model_cost.argtypes = [ctypes.c_void_p]
    lib.jepa_model_cost.restype = ctypes.c_int
    return lib


def _load_library(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    explicit = lib_path or os.environ.get("JEPA_LIB")
    if explicit:
        return _configure_lib(ctypes.CDLL(str(Path(explicit).resolve())))
    directory = Path(os.environ.get("JEPA_LIB_DIR", Path(__file__).resolve().parents[2] / "build"))
    for name in _platform_lib_names():
        path = directory / name
        if path.is_file():
            return _configure_lib(ctypes.CDLL(str(path.resolve())))
    raise FileNotFoundError(f"libjepa missing in {directory}. Set JEPA_LIB to its full path.")


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.jepa_error()
    if not raw:
        return "unknown jepa error"
    return raw.decode("utf-8", errors="replace") or "unknown jepa error"


def _as_f32(arr: object, *, ndim: int, name: str) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {a.shape}")
    return a


def _to_input(arr: np.ndarray) -> _JepaInput:
    return _JepaInput(arr.ctypes.data_as(_FLOAT_PTR), arr.size)


def _to_output(arr: np.ndarray) -> _JepaOutput:
    return _JepaOutput(arr.ctypes.data_as(_FLOAT_PTR), arr.size)


class Context:
    """Mutable execution context bound to a loaded Model."""

    def __init__(self, model: Model, handle: ctypes.c_void_p) -> None:
        self._model = model
        self._lib = model._lib
        self._handle: ctypes.c_void_p | None = handle
        self._lock = threading.Lock()

    @property
    def config(self) -> Config:
        return self._model.config

    def close(self) -> None:
        with self._lock:
            handle = self._handle
            self._handle = None
            if handle is not None:
                self._lib.jepa_context_free(handle)

    def __enter__(self) -> Context:
        if self._handle is None:
            raise RuntimeError("jepa context is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def encode(self, pixels: np.ndarray) -> np.ndarray:
        """Encode BCHW images or BCTHW video clips to one state per sample."""
        cfg = self._model.config
        frames = self._model.frames
        shape = (3,) + ((frames,) if frames > 1 else ()) + (cfg.image_size, cfg.image_size)
        px = _as_f32(pixels, ndim=len(shape) + 1, name="pixels")
        t = px.shape[0]
        if not t or px.shape[1:] != shape:
            raise ValueError(f"expected a nonempty batch of {shape}, got {px.shape}")

        out = np.empty((t, cfg.dim), dtype=np.float32)
        with self._lock:
            if self._handle is None:
                raise RuntimeError("jepa context is closed")
            rc = self._lib.jepa_encode(self._handle, _to_input(px), _to_output(out))
            if rc != 0:
                raise JepaError(rc, _last_error(self._lib))
        return out

    def _transform(self, fn, values, shape):
        out = np.empty(shape, dtype=np.float32)
        with self._lock:
            if self._handle is None:
                raise RuntimeError("jepa context is closed")
            rc = fn(self._handle, _to_input(values), _to_output(out))
            if rc:
                raise JepaError(rc, _last_error(self._lib))
        return out

    def embed_actions(self, actions: np.ndarray) -> np.ndarray:
        cfg = self._model.config
        values = _as_f32(actions, ndim=2, name="actions")
        if not cfg.action_dim or values.shape[1] != cfg.action_dim:
            raise ValueError("invalid action dimension")
        return self._transform(
            self._lib.jepa_embed_actions, values, (len(values), cfg.dim // self._model.tokens)
        )

    def _compress(self, lower, actions):
        m = self._model
        x = _as_f32(lower, ndim=2, name="lower")
        if m.level < 2 or x.shape[1] != m.lower_dim:
            raise ValueError("expected lower-level embeddings")
        if actions:
            n = (len(x) - m.window + 1) // m.stride
            fn, width = self._lib.jepa_compress_actions, m.config.action_dim
        else:
            n = 1 + (len(x) - m.window) // m.stride
            fn, width = self._lib.jepa_compress_states, m.config.dim
        if n < 1:
            raise ValueError("incomplete window")
        return self._transform(fn, x, (n, width))

    def compress_states(self, lower: np.ndarray) -> np.ndarray:
        return self._compress(lower, False)

    def compress_actions(self, lower: np.ndarray) -> np.ndarray:
        return self._compress(lower, True)

    def rollout(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Roll out [H, D] states and [H-1+K, A] actions to [H+K, D] trajectory."""
        cfg = self._model.config
        st = _as_f32(states, ndim=2, name="states")
        act = _as_f32(actions, ndim=2, name="actions")

        h, d = st.shape
        if d != cfg.dim:
            raise ValueError(f"states must have dim {cfg.dim}, got {st.shape}")
        if not (1 <= h <= cfg.history):
            raise ValueError(f"history length H must satisfy 1 <= H <= {cfg.history}, got {h}")

        n_act, a = act.shape
        if a != cfg.action_dim:
            raise ValueError(f"actions must have action_dim {cfg.action_dim}, got {act.shape}")
        k = n_act - (h - 1)
        if k < 1:
            raise ValueError(
                f"actions must have at least H={h} steps (H-1+K with K >= 1), got {n_act}"
            )

        out = np.empty((h + k, cfg.dim), dtype=np.float32)
        with self._lock:
            if self._handle is None:
                raise RuntimeError("jepa context is closed")
            rc = self._lib.jepa_rollout(
                self._handle, _to_input(st), _to_input(act), _to_output(out)
            )
            if rc != 0:
                raise JepaError(rc, _last_error(self._lib))
        return out

    def _planning_inputs(self, states, past, goal):
        cfg = self._model.config
        st = _as_f32(states, ndim=2, name="states")
        h, d = st.shape
        if d != cfg.dim:
            raise ValueError(f"states must have dim {cfg.dim}, got {st.shape}")
        if not (1 <= h <= cfg.history):
            raise ValueError(f"history length H must satisfy 1 <= H <= {cfg.history}, got {h}")

        if past is None:
            if h != 1:
                raise ValueError(f"past actions required with shape ({h - 1}, {cfg.action_dim})")
            pa = np.empty((0, cfg.action_dim), dtype=np.float32)
        else:
            pa = _as_f32(past, ndim=2, name="past")
            if pa.shape != (h - 1, cfg.action_dim):
                raise ValueError(
                    f"past must have shape ({h - 1}, {cfg.action_dim}), got {pa.shape}"
                )

        gl = _as_f32(goal, ndim=1, name="goal")
        if gl.shape != (cfg.dim,):
            raise ValueError(f"goal must have shape ({cfg.dim},), got {gl.shape}")

        return st, pa, gl

    def plan(
        self, states: np.ndarray, past: np.ndarray | None, goal: np.ndarray, params: Plan = Plan()
    ) -> np.ndarray:
        """Plan normalized [K,A] actions using CEM or MPPI."""
        st, pa, gl = self._planning_inputs(states, past, goal)
        raw = params._raw()
        out = np.empty((raw.horizon, self._model.config.action_dim), dtype=np.float32)
        with self._lock:
            if self._handle is None:
                raise RuntimeError("jepa context is closed")
            rc = self._lib.jepa_plan(
                self._handle,
                _to_input(st),
                _to_input(pa),
                _to_input(gl),
                ctypes.byref(raw),
                _to_output(out),
            )
            if rc:
                msg = self._lib.jepa_plan_error() or b"jepa_plan failed"
                raise JepaError(rc, msg.decode("utf-8", errors="replace"))
        return out

    def score(
        self,
        states: np.ndarray,
        past: np.ndarray | None,
        candidates: np.ndarray,
        goal: np.ndarray,
    ) -> np.ndarray:
        """Score [S, K, A] candidate sequences against goal [D], returning [S] costs."""
        st, pa, gl = self._planning_inputs(states, past, goal)
        cfg = self._model.config
        cand = _as_f32(candidates, ndim=3, name="candidates")
        s, k, a = cand.shape
        if s < 1 or k < 1 or a != cfg.action_dim:
            raise ValueError(
                f"candidates must have shape (S, K, {cfg.action_dim}) with S >= 1, K >= 1, "
                f"got {cand.shape}"
            )

        out = np.empty((s,), dtype=np.float32)
        with self._lock:
            if self._handle is None:
                raise RuntimeError("jepa context is closed")
            rc = self._lib.jepa_score(
                self._handle,
                _to_input(st),
                _to_input(pa),
                _to_input(cand),
                _to_input(gl),
                _to_output(out),
            )
            if rc != 0:
                raise JepaError(rc, _last_error(self._lib))
        return out


class Model:
    """Loaded immutable JEPA model with safe context lifetime management."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        device: str | None = "CPU",
        threads: int = 1,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._contexts: weakref.WeakSet[Context] = weakref.WeakSet()
        self._default_ctx: Context | None = None
        self._default_device = device
        self._default_threads = threads
        self._handle: ctypes.c_void_p | None = None
        self._lib = _load_library(lib_path)

        raw = ctypes.c_void_p()
        rc = self._lib.jepa_model_load(os.fsencode(path), ctypes.byref(raw))
        if rc != 0 or raw.value is None:
            msg = _last_error(self._lib)
            if raw.value is not None:
                self._lib.jepa_model_free(raw)
            raise JepaError(rc if rc != 0 else -1, msg)

        self._handle = raw
        self.tokens = int(self._lib.jepa_model_tokens(raw))
        self.cost = "mean_l1" if self._lib.jepa_model_cost(raw) else "squared_l2"
        h = self._lib.jepa_model_hierarchy(raw)
        self.level, self.lower_dim, self.stride, self.window = (
            h.level,
            h.lower_dim,
            h.stride,
            h.window,
        )
        self.frames = int(self._lib.jepa_model_frames(raw))
        self.config = Config._from_raw(self._lib.jepa_model_config(self._handle))

    def context(self, *, device: str | None = None, threads: int | None = None) -> Context:
        """Create a new execution context sharing this model's weights."""
        dev = self._default_device if device is None else device
        n_threads = self._default_threads if threads is None else threads
        dev_bytes = dev.encode("utf-8") if dev is not None else None

        with self._lock:
            if self._handle is None:
                raise RuntimeError("jepa model is closed")
            raw = ctypes.c_void_p()
            rc = self._lib.jepa_context_create(
                self._handle, dev_bytes, int(n_threads), ctypes.byref(raw)
            )
            if rc != 0 or raw.value is None:
                msg = _last_error(self._lib)
                if raw.value is not None:
                    self._lib.jepa_context_free(raw)
                raise JepaError(rc if rc != 0 else -1, msg)
            ctx = Context(self, raw)
            self._contexts.add(ctx)
            return ctx

    def _get_default_context(self) -> Context:
        with self._lock:
            if self._default_ctx is None or self._default_ctx._handle is None:
                self._default_ctx = self.context()
            return self._default_ctx

    def encode(self, pixels: np.ndarray) -> np.ndarray:
        return self._get_default_context().encode(pixels)

    def rollout(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return self._get_default_context().rollout(states, actions)

    def plan(
        self, states: np.ndarray, past: np.ndarray | None, goal: np.ndarray, params: Plan = Plan()
    ) -> np.ndarray:
        return self._get_default_context().plan(states, past, goal, params)

    def score(
        self,
        states: np.ndarray,
        past: np.ndarray | None,
        candidates: np.ndarray,
        goal: np.ndarray,
    ) -> np.ndarray:
        return self._get_default_context().score(states, past, candidates, goal)

    def close(self) -> None:
        with self._lock:
            handle = self._handle
            self._handle = None
            self._default_ctx = None
            contexts = list(self._contexts)
            self._contexts.clear()
            for ctx in contexts:
                ctx.close()
            if handle is not None:
                self._lib.jepa_model_free(handle)

    def __enter__(self) -> Model:
        if self._handle is None:
            raise RuntimeError("jepa model is closed")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def load(
    path: str | os.PathLike[str],
    *,
    device: str | None = "CPU",
    threads: int = 1,
    lib_path: str | os.PathLike[str] | None = None,
) -> Model:
    """Load a JEPA GGUF model."""
    return Model(path, device=device, threads=threads, lib_path=lib_path)
