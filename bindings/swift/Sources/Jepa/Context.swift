import CJepa
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

private final class Mutex: @unchecked Sendable {
    private let storage: UnsafeMutablePointer<pthread_mutex_t>

    init() {
        storage = UnsafeMutablePointer<pthread_mutex_t>.allocate(capacity: 1)
        let rc = pthread_mutex_init(storage, nil)
        precondition(rc == 0, "pthread_mutex_init failed with status \(rc)")
    }

    deinit {
        pthread_mutex_destroy(storage)
        storage.deallocate()
    }

    func withLock<T>(_ body: () throws -> T) rethrows -> T {
        let rc = pthread_mutex_lock(storage)
        precondition(rc == 0, "pthread_mutex_lock failed with status \(rc)")
        defer {
            pthread_mutex_unlock(storage)
        }
        return try body()
    }
}

private func withFloatBuffer<C: Collection, R>(
    _ values: C,
    _ body: (UnsafeBufferPointer<Float>) throws -> R
) rethrows -> R where C.Element == Float {
    if let result = try values.withContiguousStorageIfAvailable(body) {
        return result
    }
    let contiguous = Array(values)
    return try contiguous.withUnsafeBufferPointer(body)
}

private func buffersOverlap(
    _ lhs: UnsafeBufferPointer<Float>,
    _ rhs: UnsafeMutableBufferPointer<Float>
) -> Bool {
    guard lhs.count > 0, rhs.count > 0,
          let lhsBase = lhs.baseAddress,
          let rhsBase = rhs.baseAddress
    else {
        return false
    }
    let lhsStart = UInt(bitPattern: lhsBase)
    let rhsStart = UInt(bitPattern: rhsBase)
    let stride = UInt(MemoryLayout<Float>.stride)
    let lhsBytes = UInt(lhs.count) &* stride
    let rhsBytes = UInt(rhs.count) &* stride
    if lhsStart <= rhsStart {
        return (rhsStart - lhsStart) < lhsBytes
    } else {
        return (lhsStart - rhsStart) < rhsBytes
    }
}

private func makeInput(_ buffer: UnsafeBufferPointer<Float>, label: String) throws -> jepa_input {
    guard buffer.count > 0, let base = buffer.baseAddress else {
        throw JepaError.invalidArgument("\(label) must not be empty")
    }
    return jepa_input(data: base, size: buffer.count)
}

private func makeOptionalInput(_ buffer: UnsafeBufferPointer<Float>, label: String) throws -> jepa_input {
    if buffer.isEmpty {
        return jepa_input(data: nil, size: 0)
    }
    guard let base = buffer.baseAddress else {
        throw JepaError.invalidArgument("\(label) buffer has no base address")
    }
    return jepa_input(data: base, size: buffer.count)
}

private func makeOutput(
    _ buffer: UnsafeMutableBufferPointer<Float>,
    expectedCount: Int,
    label: String
) throws -> jepa_output {
    guard buffer.count == expectedCount else {
        throw JepaError.invalidArgument(
            "\(label) output buffer must have \(expectedCount) elements, got \(buffer.count)"
        )
    }
    guard let base = buffer.baseAddress else {
        throw JepaError.invalidArgument("\(label) output buffer has no base address")
    }
    return jepa_output(data: base, size: buffer.count)
}

/// A mutable execution context bound to a loaded ``Model``.
///
/// `Context` retains a strong reference to its parent ``Model`` so the underlying `jepa_model`
/// always outlives `jepa_context`. All calls into `libjepa` on a given `Context` are serialized
/// internally because each `jepa_context` supports one in-flight call at a time. Create separate
/// contexts from the same ``Model`` for parallel execution.
public final class Context: @unchecked Sendable {
    /// The model backing this execution context.
    public let model: Model

    private let handle: OpaquePointer
    private let lock = Mutex()

    /// Model architecture metadata.
    public var config: Config {
        model.config
    }

    /// Number of temporal frames per encoded input.
    public var frames: UInt32 {
        model.frames
    }

    /// Create a new execution context bound to `model`.
    ///
    /// - Parameters:
    ///   - model: Loaded JEPA model whose weights will be shared.
    ///   - device: ggml device name (default `"CPU"`).
    ///   - threads: Number of CPU backend threads (default `1`).
    public init(model: Model, device: String = "CPU", threads: Int = 1) throws {
        guard !device.utf8.contains(0) else {
            throw JepaError.invalidArgument("device name contains interior NUL byte")
        }
        guard let cThreads = Int32(exactly: threads) else {
            throw JepaError.invalidArgument("threads value \(threads) is out of range")
        }

        var raw: OpaquePointer? = nil
        let rc = withExtendedLifetime(model) {
            device.withCString { cDevice in
                jepa_context_create(model.handle, cDevice, cThreads, &raw)
            }
        }
        guard rc == 0, let handle = raw else {
            let message = lastJepaError()
            if let raw {
                jepa_context_free(raw)
            }
            throw JepaError.runtime(code: rc == 0 ? -1 : rc, message: message)
        }

        self.model = model
        self.handle = handle
    }

    deinit {
        jepa_context_free(handle)
    }

    // MARK: - Encode

    /// Encode normalized contiguous `[B, 3, frames, imageSize, imageSize]` pixels into `[B, D]` states.
    public func encode<Pixels: Collection>(
        pixels: Pixels
    ) throws -> [Float] where Pixels.Element == Float {
        try withFloatBuffer(pixels) { pixelsBuf in
            let outputCount = try validateEncode(pixelCount: pixelsBuf.count)
            return try [Float](unsafeUninitializedCapacity: outputCount) { outBuf, initialized in
                try executeEncode(pixels: pixelsBuf, into: outBuf, expectedOutput: outputCount)
                initialized = outputCount
            }
        }
    }

    /// Encode normalized pixels into a caller-owned `[B, D]` output buffer without aliasing.
    public func encode<Pixels: Collection>(
        pixels: Pixels,
        into states: UnsafeMutableBufferPointer<Float>
    ) throws where Pixels.Element == Float {
        try withFloatBuffer(pixels) { pixelsBuf in
            let outputCount = try validateEncode(pixelCount: pixelsBuf.count)
            try executeEncode(pixels: pixelsBuf, into: states, expectedOutput: outputCount)
        }
    }

    // MARK: - Rollout

    /// Roll out `[H, D]` states and `[H - 1 + K, A]` actions into a `[H + K, D]` trajectory.
    public func rollout<States: Collection, Actions: Collection>(
        states: States,
        actions: Actions
    ) throws -> [Float] where States.Element == Float, Actions.Element == Float {
        try withFloatBuffer(states) { statesBuf in
            try withFloatBuffer(actions) { actionsBuf in
                let outputCount = try validateRollout(
                    stateCount: statesBuf.count,
                    actionCount: actionsBuf.count
                )
                return try [Float](unsafeUninitializedCapacity: outputCount) { outBuf, initialized in
                    try executeRollout(
                        states: statesBuf,
                        actions: actionsBuf,
                        into: outBuf,
                        expectedOutput: outputCount
                    )
                    initialized = outputCount
                }
            }
        }
    }

    /// Roll out states and actions into a caller-owned `[H + K, D]` buffer without aliasing.
    public func rollout<States: Collection, Actions: Collection>(
        states: States,
        actions: Actions,
        into trajectory: UnsafeMutableBufferPointer<Float>
    ) throws where States.Element == Float, Actions.Element == Float {
        try withFloatBuffer(states) { statesBuf in
            try withFloatBuffer(actions) { actionsBuf in
                let outputCount = try validateRollout(
                    stateCount: statesBuf.count,
                    actionCount: actionsBuf.count
                )
                try executeRollout(
                    states: statesBuf,
                    actions: actionsBuf,
                    into: trajectory,
                    expectedOutput: outputCount
                )
            }
        }
    }

    // MARK: - Score

    /// Score `[S, K, A]` candidate action sequences against a `[D]` goal, returning `[S]` costs.
    ///
    /// - Parameters:
    ///   - states: Observed history states `[H, D]` where `1 <= H <= config.history`.
    ///   - past: Observed past actions `[H - 1, A]` (empty when `H == 1`).
    ///   - candidates: Flat row-major candidate actions `[S, K, A]`.
    ///   - goal: Target latent state `[D]`.
    ///   - horizon: Forecast horizon `K >= 1`.
    public func score<
        States: Collection,
        Past: Collection,
        Candidates: Collection,
        Goal: Collection
    >(
        states: States,
        past: Past,
        candidates: Candidates,
        goal: Goal,
        horizon: Int
    ) throws -> [Float]
    where
        States.Element == Float,
        Past.Element == Float,
        Candidates.Element == Float,
        Goal.Element == Float
    {
        try withFloatBuffer(states) { statesBuf in
            try withFloatBuffer(past) { pastBuf in
                try withFloatBuffer(candidates) { candidatesBuf in
                    try withFloatBuffer(goal) { goalBuf in
                        let candidateCount = try validateScoreByHorizon(
                            stateCount: statesBuf.count,
                            pastCount: pastBuf.count,
                            candidateElementCount: candidatesBuf.count,
                            goalCount: goalBuf.count,
                            horizon: horizon
                        )
                        return try [Float](unsafeUninitializedCapacity: candidateCount) { outBuf, initialized in
                            try executeScore(
                                states: statesBuf,
                                past: pastBuf,
                                candidates: candidatesBuf,
                                goal: goalBuf,
                                into: outBuf,
                                expectedCandidateCount: candidateCount
                            )
                            initialized = candidateCount
                        }
                    }
                }
            }
        }
    }

    /// Score `[S, K, A]` candidate action sequences from a single observed state (`H == 1`, no past actions).
    public func score<
        States: Collection,
        Candidates: Collection,
        Goal: Collection
    >(
        states: States,
        candidates: Candidates,
        goal: Goal,
        horizon: Int
    ) throws -> [Float]
    where
        States.Element == Float,
        Candidates.Element == Float,
        Goal.Element == Float
    {
        try score(
            states: states,
            past: EmptyCollection<Float>(),
            candidates: candidates,
            goal: goal,
            horizon: horizon
        )
    }

    /// Score `[S, K, A]` candidate action sequences when the candidate count `S` is known.
    public func score<
        States: Collection,
        Past: Collection,
        Candidates: Collection,
        Goal: Collection
    >(
        states: States,
        past: Past,
        candidates: Candidates,
        goal: Goal,
        candidateCount: Int
    ) throws -> [Float]
    where
        States.Element == Float,
        Past.Element == Float,
        Candidates.Element == Float,
        Goal.Element == Float
    {
        try withFloatBuffer(states) { statesBuf in
            try withFloatBuffer(past) { pastBuf in
                try withFloatBuffer(candidates) { candidatesBuf in
                    try withFloatBuffer(goal) { goalBuf in
                        try validateScoreByCandidateCount(
                            stateCount: statesBuf.count,
                            pastCount: pastBuf.count,
                            candidateElementCount: candidatesBuf.count,
                            goalCount: goalBuf.count,
                            candidateCount: candidateCount
                        )
                        return try [Float](unsafeUninitializedCapacity: candidateCount) { outBuf, initialized in
                            try executeScore(
                                states: statesBuf,
                                past: pastBuf,
                                candidates: candidatesBuf,
                                goal: goalBuf,
                                into: outBuf,
                                expectedCandidateCount: candidateCount
                            )
                            initialized = candidateCount
                        }
                    }
                }
            }
        }
    }

    /// Score `[S, K, A]` candidate action sequences from a single observed state (`H == 1`) with known `candidateCount`.
    public func score<
        States: Collection,
        Candidates: Collection,
        Goal: Collection
    >(
        states: States,
        candidates: Candidates,
        goal: Goal,
        candidateCount: Int
    ) throws -> [Float]
    where
        States.Element == Float,
        Candidates.Element == Float,
        Goal.Element == Float
    {
        try score(
            states: states,
            past: EmptyCollection<Float>(),
            candidates: candidates,
            goal: goal,
            candidateCount: candidateCount
        )
    }

    /// Score `[S, K, A]` candidate action sequences into a caller-owned `[S]` buffer without aliasing.
    public func score<
        States: Collection,
        Past: Collection,
        Candidates: Collection,
        Goal: Collection
    >(
        states: States,
        past: Past,
        candidates: Candidates,
        goal: Goal,
        into costs: UnsafeMutableBufferPointer<Float>
    ) throws
    where
        States.Element == Float,
        Past.Element == Float,
        Candidates.Element == Float,
        Goal.Element == Float
    {
        try withFloatBuffer(states) { statesBuf in
            try withFloatBuffer(past) { pastBuf in
                try withFloatBuffer(candidates) { candidatesBuf in
                    try withFloatBuffer(goal) { goalBuf in
                        let candidateCount = costs.count
                        try validateScoreByCandidateCount(
                            stateCount: statesBuf.count,
                            pastCount: pastBuf.count,
                            candidateElementCount: candidatesBuf.count,
                            goalCount: goalBuf.count,
                            candidateCount: candidateCount
                        )
                        try executeScore(
                            states: statesBuf,
                            past: pastBuf,
                            candidates: candidatesBuf,
                            goal: goalBuf,
                            into: costs,
                            expectedCandidateCount: candidateCount
                        )
                    }
                }
            }
        }
    }

    /// Score `[S, K, A]` candidate action sequences from a single observed state (`H == 1`) into a caller-owned buffer.
    public func score<
        States: Collection,
        Candidates: Collection,
        Goal: Collection
    >(
        states: States,
        candidates: Candidates,
        goal: Goal,
        into costs: UnsafeMutableBufferPointer<Float>
    ) throws
    where
        States.Element == Float,
        Candidates.Element == Float,
        Goal.Element == Float
    {
        try score(
            states: states,
            past: EmptyCollection<Float>(),
            candidates: candidates,
            goal: goal,
            into: costs
        )
    }

    // MARK: - Private validation & FFI execution

    private func validateEncode(pixelCount: Int) throws -> Int {
        let elementsPerInput = try config.inputElementCount()
        guard let dim = Int(exactly: config.dim), dim > 0 else {
            throw JepaError.invalidArgument("invalid model latent dimension")
        }
        guard pixelCount > 0, pixelCount % elementsPerInput == 0 else {
            throw JepaError.invalidArgument(
                "pixels must be a positive multiple of \(elementsPerInput) " +
                "(3 * \(config.frames) * \(config.imageSize) * \(config.imageSize)), got \(pixelCount)"
            )
        }
        let batch = pixelCount / elementsPerInput
        return try checkedMultiply(batch, dim, label: "states")
    }

    private func executeEncode(
        pixels: UnsafeBufferPointer<Float>,
        into states: UnsafeMutableBufferPointer<Float>,
        expectedOutput: Int
    ) throws {
        guard !buffersOverlap(pixels, states) else {
            throw JepaError.invalidArgument("encode input and output buffers must not overlap")
        }
        let pixelsInput = try makeInput(pixels, label: "pixels")
        let statesOutput = try makeOutput(states, expectedCount: expectedOutput, label: "states")

        try lock.withLock {
            try withExtendedLifetime(self) {
                let rc = jepa_encode(handle, pixelsInput, statesOutput)
                if rc != 0 {
                    throw JepaError.runtime(code: rc, message: lastJepaError())
                }
            }
        }
    }

    private func validatePredictorHistory(stateCount: Int) throws -> (history: Int, dim: Int, actionDim: Int) {
        guard config.hasPredictor else {
            throw JepaError.invalidArgument("model has no predictor")
        }
        guard let dim = Int(exactly: config.dim), dim > 0,
              let actionDim = Int(exactly: config.actionDim), actionDim > 0,
              let maxHistory = Int(exactly: config.history), maxHistory > 0
        else {
            throw JepaError.invalidArgument("invalid model predictor dimensions")
        }
        guard stateCount > 0, stateCount % dim == 0 else {
            throw JepaError.invalidArgument(
                "states must be a positive multiple of dim (\(dim)), got \(stateCount)"
            )
        }
        let historyLength = stateCount / dim
        guard historyLength >= 1, historyLength <= maxHistory else {
            throw JepaError.invalidArgument(
                "history length H must satisfy 1 <= H <= \(maxHistory), got \(historyLength)"
            )
        }
        return (historyLength, dim, actionDim)
    }

    private func validateRollout(stateCount: Int, actionCount: Int) throws -> Int {
        let (historyLength, dim, actionDim) = try validatePredictorHistory(stateCount: stateCount)
        guard actionCount > 0, actionCount % actionDim == 0 else {
            throw JepaError.invalidArgument(
                "actions must be a positive multiple of actionDim (\(actionDim)), got \(actionCount)"
            )
        }
        let actionSteps = actionCount / actionDim
        guard actionSteps >= historyLength else {
            throw JepaError.invalidArgument(
                "actions must contain at least H=\(historyLength) steps (H - 1 + K with K >= 1), got \(actionSteps)"
            )
        }
        let totalSteps = try checkedAdd(actionSteps, 1, label: "trajectory steps")
        return try checkedMultiply(totalSteps, dim, label: "trajectory")
    }

    private func executeRollout(
        states: UnsafeBufferPointer<Float>,
        actions: UnsafeBufferPointer<Float>,
        into trajectory: UnsafeMutableBufferPointer<Float>,
        expectedOutput: Int
    ) throws {
        guard !buffersOverlap(states, trajectory), !buffersOverlap(actions, trajectory) else {
            throw JepaError.invalidArgument("rollout input and output buffers must not overlap")
        }
        let statesInput = try makeInput(states, label: "states")
        let actionsInput = try makeInput(actions, label: "actions")
        let trajectoryOutput = try makeOutput(
            trajectory,
            expectedCount: expectedOutput,
            label: "trajectory"
        )

        try lock.withLock {
            try withExtendedLifetime(self) {
                let rc = jepa_rollout(handle, statesInput, actionsInput, trajectoryOutput)
                if rc != 0 {
                    throw JepaError.runtime(code: rc, message: lastJepaError())
                }
            }
        }
    }

    private func validateScorePrefix(
        stateCount: Int,
        pastCount: Int,
        goalCount: Int
    ) throws -> Int {
        let (historyLength, dim, actionDim) = try validatePredictorHistory(stateCount: stateCount)
        let expectedPast = try checkedMultiply(historyLength - 1, actionDim, label: "past actions")
        guard pastCount == expectedPast else {
            throw JepaError.invalidArgument(
                "past actions must have \(expectedPast) elements ((H - 1) * A), got \(pastCount)"
            )
        }
        guard goalCount == dim else {
            throw JepaError.invalidArgument(
                "goal must have \(dim) elements, got \(goalCount)"
            )
        }
        return actionDim
    }

    private func validateScoreByHorizon(
        stateCount: Int,
        pastCount: Int,
        candidateElementCount: Int,
        goalCount: Int,
        horizon: Int
    ) throws -> Int {
        let actionDim = try validateScorePrefix(
            stateCount: stateCount,
            pastCount: pastCount,
            goalCount: goalCount
        )
        guard horizon >= 1 else {
            throw JepaError.invalidArgument("horizon K must be at least 1, got \(horizon)")
        }
        let perCandidate = try checkedMultiply(horizon, actionDim, label: "candidate actions")
        guard candidateElementCount > 0, candidateElementCount % perCandidate == 0 else {
            throw JepaError.invalidArgument(
                "candidates must be a positive multiple of K * A (\(perCandidate)), got \(candidateElementCount)"
            )
        }
        return candidateElementCount / perCandidate
    }

    private func validateScoreByCandidateCount(
        stateCount: Int,
        pastCount: Int,
        candidateElementCount: Int,
        goalCount: Int,
        candidateCount: Int
    ) throws {
        let actionDim = try validateScorePrefix(
            stateCount: stateCount,
            pastCount: pastCount,
            goalCount: goalCount
        )
        guard candidateCount >= 1 else {
            throw JepaError.invalidArgument(
                "candidateCount S must be at least 1, got \(candidateCount)"
            )
        }
        let stride = try checkedMultiply(candidateCount, actionDim, label: "candidates")
        guard candidateElementCount > 0, candidateElementCount % stride == 0 else {
            throw JepaError.invalidArgument(
                "candidates must be a positive multiple of S * A (\(stride)), got \(candidateElementCount)"
            )
        }
    }

    private func executeScore(
        states: UnsafeBufferPointer<Float>,
        past: UnsafeBufferPointer<Float>,
        candidates: UnsafeBufferPointer<Float>,
        goal: UnsafeBufferPointer<Float>,
        into costs: UnsafeMutableBufferPointer<Float>,
        expectedCandidateCount: Int
    ) throws {
        guard !buffersOverlap(states, costs),
              !buffersOverlap(past, costs),
              !buffersOverlap(candidates, costs),
              !buffersOverlap(goal, costs)
        else {
            throw JepaError.invalidArgument("score input and output buffers must not overlap")
        }
        let statesInput = try makeInput(states, label: "states")
        let pastInput = try makeOptionalInput(past, label: "past actions")
        let candidatesInput = try makeInput(candidates, label: "candidates")
        let goalInput = try makeInput(goal, label: "goal")
        let costsOutput = try makeOutput(
            costs,
            expectedCount: expectedCandidateCount,
            label: "costs"
        )

        try lock.withLock {
            try withExtendedLifetime(self) {
                let rc = jepa_score(
                    handle,
                    statesInput,
                    pastInput,
                    candidatesInput,
                    goalInput,
                    costsOutput
                )
                if rc != 0 {
                    throw JepaError.runtime(code: rc, message: lastJepaError())
                }
            }
        }
    }
}
