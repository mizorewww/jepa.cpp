import CJepa

/// Immutable architecture metadata reported by a loaded JEPA model.
public struct Config: Equatable, Hashable, Sendable {
    public let imageSize: UInt32
    public let patchSize: UInt32
    public let dim: UInt32
    public let depth: UInt32
    public let heads: UInt32
    public let cls: UInt32
    public let actionDim: UInt32
    public let history: UInt32
    public let predDepth: UInt32
    public let predHeads: UInt32
    public let frames: UInt32

    public init(
        imageSize: UInt32,
        patchSize: UInt32,
        dim: UInt32,
        depth: UInt32,
        heads: UInt32,
        cls: UInt32,
        actionDim: UInt32,
        history: UInt32,
        predDepth: UInt32,
        predHeads: UInt32,
        frames: UInt32 = 1
    ) {
        self.imageSize = imageSize
        self.patchSize = patchSize
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.cls = cls
        self.actionDim = actionDim
        self.history = history
        self.predDepth = predDepth
        self.predHeads = predHeads
        self.frames = frames
    }

    internal init(raw: jepa_config, frames: UInt32) {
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
        self.frames = frames
    }

    /// Whether the encoder uses a CLS token instead of mean-pooling patch tokens.
    public var hasClsToken: Bool {
        cls != 0
    }

    /// Whether the model includes an action-conditioned world-model predictor.
    public var hasPredictor: Bool {
        actionDim > 0
    }

    /// Number of float32 elements in one encoded input item (`3 * frames * imageSize * imageSize`).
    public func inputElementCount() throws -> Int {
        guard let f = Int(exactly: frames), f > 0,
              let s = Int(exactly: imageSize), s > 0
        else {
            throw JepaError.invalidArgument("invalid model frame or image dimensions")
        }
        let cf = try checkedMultiply(3, f, label: "pixels")
        let cfs = try checkedMultiply(cf, s, label: "pixels")
        return try checkedMultiply(cfs, s, label: "pixels")
    }
}
