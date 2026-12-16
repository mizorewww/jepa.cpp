import CJepa

/// An immutable loaded JEPA GGUF model.
///
/// `Model` owns the underlying `jepa_model` handle and releases it automatically in `deinit`.
/// Every ``Context`` retains a strong reference to its parent `Model`, guaranteeing that the
/// model always outlives all contexts created from it.
public final class Model: @unchecked Sendable {
    internal let handle: OpaquePointer

    /// Validated model architecture metadata (including frame count).
    public let config: Config

    /// Number of temporal frames per encoded input (`1` for image encoders, `> 1` for video encoders).
    public let frames: UInt32

    /// Load a JEPA model from a GGUF file on disk.
    public init(path: String) throws {
        let abi = jepa_abi_version()
        guard abi == JEPA_ABI_VERSION else {
            throw JepaError.runtime(code: -1, message: "expected libjepa ABI \(JEPA_ABI_VERSION), found \(abi)")
        }
        guard !path.utf8.contains(0) else {
            throw JepaError.invalidArgument("model path contains interior NUL byte")
        }

        var raw: OpaquePointer? = nil
        let rc = path.withCString { cPath in
            jepa_model_load(cPath, &raw)
        }
        guard rc == 0, let handle = raw else {
            let message = lastJepaError()
            if let raw {
                jepa_model_free(raw)
            }
            throw JepaError.runtime(code: rc == 0 ? -1 : rc, message: message)
        }

        let rawConfig = jepa_model_config(handle)
        let modelFrames = jepa_model_frames(handle)

        self.handle = handle
        self.frames = modelFrames
        self.config = Config(raw: rawConfig, frames: modelFrames)
    }

    deinit {
        jepa_model_free(handle)
    }

    /// Create an execution context sharing this model's weights.
    ///
    /// - Parameters:
    ///   - device: ggml backend device name (default `"CPU"`).
    ///   - threads: Number of CPU worker threads (default `1`).
    public func makeContext(device: String = "CPU", threads: Int = 1) throws -> Context {
        try Context(model: self, device: device, threads: threads)
    }
}
