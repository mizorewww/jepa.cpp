import CJepa
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

struct JepaError: Error, CustomStringConvertible {
    let code: Int32
    let message: String

    var description: String {
        "jepa error (\(code)): \(message)"
    }
}

struct JepaConfig: Equatable, Sendable {
    let imageSize: UInt32
    let patchSize: UInt32
    let dim: UInt32
    let depth: UInt32
    let heads: UInt32
    let cls: UInt32
    let actionDim: UInt32
    let history: UInt32
    let predDepth: UInt32
    let predHeads: UInt32

    init(raw: jepa_config) {
        self.imageSize = raw.image_size
        self.patchSize = raw.patch_size
        self.dim = raw.dim
        self.depth = raw.depth
        self.heads = raw.heads
        self.cls = raw.cls
        self.actionDim = raw.action_dim
        self.history = raw.history
        self.predDepth = raw.pred_depth
        self.predHeads = raw.pred_heads
    }
}

private func lastJepaError() -> String {
    guard let ptr = jepa_error() else {
        return "unknown jepa error"
    }
    let msg = String(cString: ptr)
    return msg.isEmpty ? "unknown jepa error" : msg
}

final class JepaModel: @unchecked Sendable {
    private let handle: OpaquePointer

    init(path: String) throws {
        guard !path.utf8.contains(0) else {
            throw JepaError(code: -1, message: "model path contains interior NUL byte")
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
            throw JepaError(code: rc == 0 ? -1 : rc, message: message)
        }
        self.handle = handle
    }

    var config: JepaConfig {
        JepaConfig(raw: jepa_model_config(handle))
    }

    deinit {
        jepa_model_free(handle)
    }
}

private func writeStderr(_ text: String) {
    var line = text + "\n"
    line.withUTF8 { buf in
        if let base = buf.baseAddress {
            _ = write(STDERR_FILENO, base, buf.count)
        }
    }
}

private func run() -> Int32 {
    let args = CommandLine.arguments
    guard args.count == 2 else {
        let program = args.first ?? "jepa-smoke"
        writeStderr("usage: \(program) <model.gguf>")
        return 2
    }

    do {
        let model = try JepaModel(path: args[1])
        let cfg = model.config
        print(
            "image_size=\(cfg.imageSize) patch_size=\(cfg.patchSize) dim=\(cfg.dim) " +
            "depth=\(cfg.depth) heads=\(cfg.heads) cls=\(cfg.cls) " +
            "action_dim=\(cfg.actionDim) history=\(cfg.history) " +
            "pred_depth=\(cfg.predDepth) pred_heads=\(cfg.predHeads)"
        )
        return 0
    } catch {
        writeStderr("\(error)")
        return 1
    }
}

exit(run())
