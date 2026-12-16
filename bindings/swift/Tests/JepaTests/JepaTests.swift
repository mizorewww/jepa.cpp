import Dispatch
import Foundation
import Jepa
import XCTest

final class JepaTests: XCTestCase {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath, isDirectory: false)
            .deletingLastPathComponent() // JepaTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // swift
            .deletingLastPathComponent() // bindings
            .deletingLastPathComponent() // repo root
    }

    private static var sampleDir: URL {
        if let env = ProcessInfo.processInfo.environment["JEPA_SAMPLE_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return repoRoot
            .appendingPathComponent("build", isDirectory: true)
            .appendingPathComponent("sample", isDirectory: true)
    }

    private func requireFixtureModel(in dir: URL) throws -> URL {
        let modelURL = dir.appendingPathComponent("model.gguf")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: modelURL.path),
            "Offline fixture model not found at \(modelURL.path)"
        )
        return modelURL
    }

    private func readFloat32File(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        XCTAssertFalse(data.isEmpty, "Fixture file \(url.path) must not be empty")
        XCTAssertEqual(data.count % 4, 0, "Fixture file \(url.path) must have 4-byte float32 elements")
        let count = data.count / 4
        var result = [Float]()
        result.reserveCapacity(count)
        data.withUnsafeBytes { raw in
            for i in 0..<count {
                let offset = i * 4
                let bits =
                    UInt32(raw[offset])
                    | (UInt32(raw[offset + 1]) << 8)
                    | (UInt32(raw[offset + 2]) << 16)
                    | (UInt32(raw[offset + 3]) << 24)
                result.append(Float(bitPattern: bits))
            }
        }
        return result
    }

    private func assertFP32Close(
        _ actual: [Float],
        _ reference: ArraySlice<Float>,
        atol: Float = 1e-4,
        rtol: Float = 1e-4,
        label: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, reference.count, "\(label) length mismatch", file: file, line: line)
        let refStart = reference.startIndex
        for i in 0..<min(actual.count, reference.count) {
            let got = actual[i]
            let expected = reference[refStart + i]
            XCTAssertTrue(got.isFinite, "\(label)[\(i)] is non-finite: \(got)", file: file, line: line)
            XCTAssertTrue(expected.isFinite, "\(label) reference[\(i)] is non-finite: \(expected)", file: file, line: line)
            let err = abs(got - expected)
            let limit = atol + rtol * abs(expected)
            XCTAssertLessThanOrEqual(
                err,
                limit,
                "\(label)[\(i)] mismatch: got \(got), expected \(expected) (abs=\(err), limit=\(limit))",
                file: file,
                line: line
            )
        }
    }

    // MARK: - Error handling

    func testInvalidModelPaths() {
        XCTAssertThrowsError(try Model(path: "/nonexistent/jepa-does-not-exist.gguf")) { error in
            guard case let JepaError.runtime(code, message) = error else {
                return XCTFail("Expected JepaError.runtime, got \(error)")
            }
            XCTAssertNotEqual(code, 0)
            XCTAssertFalse(message.isEmpty)
        }

        XCTAssertThrowsError(try Model(path: "")) { error in
            guard case let JepaError.runtime(code, message) = error else {
                return XCTFail("Expected JepaError.runtime, got \(error)")
            }
            XCTAssertNotEqual(code, 0)
            XCTAssertFalse(message.isEmpty)
        }

        XCTAssertThrowsError(try Model(path: "model\0.gguf")) { error in
            guard case JepaError.invalidArgument = error else {
                return XCTFail("Expected JepaError.invalidArgument, got \(error)")
            }
        }
    }

    func testContextInvalidParameters() throws {
        let modelURL = try requireFixtureModel(in: Self.sampleDir)
        let model = try Model(path: modelURL.path)

        XCTAssertThrowsError(try model.makeContext(device: "CPU\0extra", threads: 1)) { error in
            guard case JepaError.invalidArgument = error else {
                return XCTFail("Expected JepaError.invalidArgument, got \(error)")
            }
        }

        XCTAssertThrowsError(try model.makeContext(device: "CPU", threads: Int.max)) { error in
            guard case JepaError.invalidArgument = error else {
                return XCTFail("Expected JepaError.invalidArgument, got \(error)")
            }
        }

        XCTAssertThrowsError(try model.makeContext(device: "CPU", threads: 0)) { error in
            guard case let JepaError.runtime(code, message) = error else {
                return XCTFail("Expected JepaError.runtime, got \(error)")
            }
            XCTAssertNotEqual(code, 0)
            XCTAssertFalse(message.isEmpty)
        }

        XCTAssertThrowsError(try model.makeContext(device: "NONEXISTENT_DEVICE", threads: 1)) { error in
            guard case let JepaError.runtime(code, message) = error else {
                return XCTFail("Expected JepaError.runtime, got \(error)")
            }
            XCTAssertNotEqual(code, 0)
            XCTAssertFalse(message.isEmpty)
        }
    }

    // MARK: - FP32 World Model Fixture Parity

    func testWorldModelFixtureFP32Parity() throws {
        let dir = Self.sampleDir
        let modelURL = try requireFixtureModel(in: dir)
        let model = try Model(path: modelURL.path)
        let cfg = model.config

        XCTAssertEqual(cfg.frames, model.frames)
        XCTAssertEqual(model.frames, 1)
        XCTAssertTrue(cfg.hasPredictor)
        XCTAssertTrue(cfg.hasClsToken)

        let ctx = try model.makeContext(device: "CPU", threads: 2)
        XCTAssertEqual(ctx.config, cfg)
        XCTAssertEqual(ctx.frames, model.frames)

        let pixels = try readFloat32File(dir.appendingPathComponent("pixels.bin"))
        let states = try readFloat32File(dir.appendingPathComponent("states.bin"))
        let actions = try readFloat32File(dir.appendingPathComponent("actions.bin"))
        let trajectory = try readFloat32File(dir.appendingPathComponent("trajectory.bin"))
        let candidates = try readFloat32File(dir.appendingPathComponent("candidates.bin"))
        let scores = try readFloat32File(dir.appendingPathComponent("scores.bin"))
        let shortRef = try readFloat32File(dir.appendingPathComponent("short.bin"))

        let dim = Int(cfg.dim)
        let actionDim = Int(cfg.actionDim)
        let history = Int(cfg.history)
        let itemCount = try cfg.inputElementCount()
        let horizon = actions.count / actionDim - (history - 1)

        // Encode full batch & single item & caller-owned buffer
        let encoded = try ctx.encode(pixels: pixels)
        assertFP32Close(encoded, states[...], label: "encode")

        let single = try ctx.encode(pixels: pixels[0..<itemCount])
        assertFP32Close(single, states[0..<dim], label: "single")

        var encodeInto = [Float](repeating: .nan, count: states.count)
        try encodeInto.withUnsafeMutableBufferPointer { buf in
            try ctx.encode(pixels: pixels, into: buf)
        }
        assertFP32Close(encodeInto, states[...], label: "encode(into:)")

        // Rollout full history & caller-owned buffer
        let initial = states[0 ..< history * dim]
        let goal = states[history * dim ..< (history + 1) * dim]
        let past = actions[0 ..< (history - 1) * actionDim]

        let rolled = try ctx.rollout(states: initial, actions: actions)
        assertFP32Close(rolled, trajectory[...], label: "rollout")

        var rolloutInto = [Float](repeating: .nan, count: trajectory.count)
        try rolloutInto.withUnsafeMutableBufferPointer { buf in
            try ctx.rollout(states: initial, actions: actions, into: buf)
        }
        assertFP32Close(rolloutInto, trajectory[...], label: "rollout(into:)")

        // Short history (H = 1) rollout
        let shortHorizon = shortRef.count / dim - 1
        let shortPath = try ctx.rollout(
            states: states[0..<dim],
            actions: actions[0 ..< shortHorizon * actionDim]
        )
        assertFP32Close(shortPath, shortRef[...], label: "short rollout")

        // Score by horizon, by candidateCount, and into caller-owned buffer
        let costsByHorizon = try ctx.score(
            states: initial,
            past: past,
            candidates: candidates,
            goal: goal,
            horizon: horizon
        )
        assertFP32Close(costsByHorizon, scores[...], label: "score(horizon:)")

        let bestActual = costsByHorizon.enumerated().min(by: { $0.element < $1.element })?.offset
        let bestExpected = scores.enumerated().min(by: { $0.element < $1.element })?.offset
        XCTAssertEqual(bestActual, bestExpected, "Winning candidate index must match reference")

        let costsByCount = try ctx.score(
            states: initial,
            past: past,
            candidates: candidates,
            goal: goal,
            candidateCount: scores.count
        )
        assertFP32Close(costsByCount, scores[...], label: "score(candidateCount:)")

        var costsInto = [Float](repeating: .nan, count: scores.count)
        try costsInto.withUnsafeMutableBufferPointer { buf in
            try ctx.score(
                states: initial,
                past: past,
                candidates: candidates,
                goal: goal,
                into: buf
            )
        }
        assertFP32Close(costsInto, scores[...], label: "score(into:)")

        // H = 1 scoring with empty literal past and omitted past vs serial rollout
        var serialH1 = [Float]()
        let perCandidate = horizon * actionDim
        for i in 0..<scores.count {
            let cand = candidates[(i * perCandidate) ..< ((i + 1) * perCandidate)]
            let traj = try ctx.rollout(states: states[0..<dim], actions: cand)
            let finalStart = horizon * dim
            var sqDist: Float = 0
            for j in 0..<dim {
                let delta = traj[finalStart + j] - goal[goal.startIndex + j]
                sqDist += delta * delta
            }
            serialH1.append(sqDist)
        }

        let scoreH1EmptyPast = try ctx.score(
            states: states[0..<dim],
            past: [],
            candidates: candidates,
            goal: goal,
            horizon: horizon
        )
        assertFP32Close(scoreH1EmptyPast, serialH1[...], label: "score(H=1, past: [])")

        let scoreH1OmittedPast = try ctx.score(
            states: states[0..<dim],
            candidates: candidates,
            goal: goal,
            horizon: horizon
        )
        assertFP32Close(scoreH1OmittedPast, serialH1[...], label: "score(H=1, omitted past)")

        // Repeated reversed candidates (also exercises larger batched predictor dispatch)
        var manyCandidates = [Float]()
        var expectedMany = [Float]()
        manyCandidates.reserveCapacity(20 * perCandidate)
        expectedMany.reserveCapacity(20)
        for i in 0..<20 {
            let src = scores.count - 1 - (i % scores.count)
            manyCandidates.append(contentsOf: candidates[(src * perCandidate) ..< ((src + 1) * perCandidate)])
            expectedMany.append(scores[src])
        }
        let manyCosts = try ctx.score(
            states: initial,
            past: past,
            candidates: manyCandidates,
            goal: goal,
            horizon: horizon
        )
        assertFP32Close(manyCosts, expectedMany[...], label: "repeated candidates")
    }

    // MARK: - Encoder-Only & Video Encoders (jepa_model_frames)

    func testEncoderAndVideoModelFixtures() throws {
        let cases: [(name: String, expectedFrames: UInt32, expectedCls: Bool)] = [
            ("ijepa", 1, false),
            ("lejepa", 1, true),
            ("vjepa", 4, false),
            ("vjepa2", 4, false),
        ]

        var ranAny = false
        for spec in cases {
            let dir = Self.sampleDir.appendingPathComponent(spec.name, isDirectory: true)
            let modelURL = dir.appendingPathComponent("model.gguf")
            guard FileManager.default.fileExists(atPath: modelURL.path) else {
                continue
            }
            ranAny = true

            let model = try Model(path: modelURL.path)
            XCTAssertEqual(model.frames, spec.expectedFrames, "\(spec.name) frames mismatch")
            XCTAssertEqual(model.config.frames, spec.expectedFrames)
            XCTAssertEqual(model.config.hasClsToken, spec.expectedCls)
            XCTAssertFalse(model.config.hasPredictor)

            let ctx = try model.makeContext(device: "CPU", threads: 2)
            let pixels = try readFloat32File(dir.appendingPathComponent("pixels.bin"))
            let states = try readFloat32File(dir.appendingPathComponent("states.bin"))

            let encoded = try ctx.encode(pixels: pixels)
            assertFP32Close(encoded, states[...], label: "\(spec.name) encode")

            let itemCount = try model.config.inputElementCount()
            let dim = Int(model.config.dim)
            let single = try ctx.encode(pixels: pixels[0..<itemCount])
            assertFP32Close(single, states[0..<dim], label: "\(spec.name) single")

            // Encoder-only models must reject rollout and score.
            XCTAssertThrowsError(try ctx.rollout(states: single, actions: [0, 0])) { error in
                guard case JepaError.invalidArgument = error else {
                    return XCTFail("Expected invalidArgument for rollout on \(spec.name), got \(error)")
                }
            }
            XCTAssertThrowsError(
                try ctx.score(states: single, candidates: [0, 0], goal: single, horizon: 1)
            ) { error in
                guard case JepaError.invalidArgument = error else {
                    return XCTFail("Expected invalidArgument for score on \(spec.name), got \(error)")
                }
            }
        }

        try XCTSkipUnless(ranAny, "No encoder fixtures found under \(Self.sampleDir.path)")
    }

    // MARK: - Shape Validation & Aliasing Protection

    func testValidationAndAliasingChecks() throws {
        let modelURL = try requireFixtureModel(in: Self.sampleDir)
        let model = try Model(path: modelURL.path)
        let ctx = try model.makeContext(device: "CPU", threads: 1)
        let cfg = model.config
        let dim = Int(cfg.dim)
        let actionDim = Int(cfg.actionDim)
        let history = Int(cfg.history)
        let itemCount = try cfg.inputElementCount()

        // Encode invalid sizes
        XCTAssertThrowsError(try ctx.encode(pixels: []))
        XCTAssertThrowsError(try ctx.encode(pixels: [Float](repeating: 0, count: itemCount - 1)))

        var wrongOut = [Float](repeating: 0, count: dim + 1)
        try wrongOut.withUnsafeMutableBufferPointer { buf in
            XCTAssertThrowsError(
                try ctx.encode(pixels: [Float](repeating: 0, count: itemCount), into: buf)
            )
        }

        // Encode aliasing check
        var sharedEncodeBuf = [Float](repeating: 1.0, count: itemCount)
        try sharedEncodeBuf.withUnsafeMutableBufferPointer { full in
            let inputSlice = UnsafeBufferPointer(start: full.baseAddress, count: itemCount)
            let aliasedOut = UnsafeMutableBufferPointer(start: full.baseAddress, count: dim)
            XCTAssertThrowsError(try ctx.encode(pixels: inputSlice, into: aliasedOut)) { error in
                guard case JepaError.invalidArgument = error else {
                    return XCTFail("Expected invalidArgument for aliased encode buffers, got \(error)")
                }
            }
        }

        // Rollout invalid sizes
        let validStates = [Float](repeating: 0, count: history * dim)
        let tooFewActions = [Float](repeating: 0, count: (history - 1) * actionDim)
        XCTAssertThrowsError(try ctx.rollout(states: [], actions: [Float](repeating: 0, count: actionDim)))
        XCTAssertThrowsError(
            try ctx.rollout(
                states: [Float](repeating: 0, count: (history + 1) * dim),
                actions: [Float](repeating: 0, count: (history + 1) * actionDim)
            )
        )
        XCTAssertThrowsError(try ctx.rollout(states: validStates, actions: tooFewActions))

        // Rollout aliasing check
        var sharedRolloutBuf = [Float](repeating: 0, count: (history + 1) * dim)
        let oneStepActions = [Float](repeating: 0, count: history * actionDim)
        try sharedRolloutBuf.withUnsafeMutableBufferPointer { full in
            let statesView = UnsafeBufferPointer(start: full.baseAddress, count: history * dim)
            XCTAssertThrowsError(
                try ctx.rollout(states: statesView, actions: oneStepActions, into: full)
            ) { error in
                guard case JepaError.invalidArgument = error else {
                    return XCTFail("Expected invalidArgument for aliased rollout buffers, got \(error)")
                }
            }
        }

        // Score invalid sizes
        let validPast = [Float](repeating: 0, count: (history - 1) * actionDim)
        let validCandidates = [Float](repeating: 0, count: 2 * 3 * actionDim)
        let validGoal = [Float](repeating: 0, count: dim)

        XCTAssertThrowsError(
            try ctx.score(states: validStates, past: [], candidates: validCandidates, goal: validGoal, horizon: 3)
        )
        XCTAssertThrowsError(
            try ctx.score(states: validStates, past: validPast, candidates: validCandidates, goal: validGoal, horizon: 0)
        )
        XCTAssertThrowsError(
            try ctx.score(states: validStates, past: validPast, candidates: validCandidates, goal: validGoal, candidateCount: 0)
        )
        XCTAssertThrowsError(
            try ctx.score(states: validStates, past: validPast, candidates: validCandidates, goal: [Float](repeating: 0, count: dim - 1), horizon: 3)
        )
        XCTAssertThrowsError(
            try ctx.score(states: validStates, past: validPast, candidates: [Float](repeating: 0, count: 5), goal: validGoal, horizon: 3)
        )

        // Score aliasing check
        var sharedGoalAndCost = [Float](repeating: 0, count: dim)
        try sharedGoalAndCost.withUnsafeMutableBufferPointer { full in
            let goalView = UnsafeBufferPointer(start: full.baseAddress, count: dim)
            let aliasedCosts = UnsafeMutableBufferPointer(start: full.baseAddress, count: 2)
            XCTAssertThrowsError(
                try ctx.score(
                    states: validStates,
                    past: validPast,
                    candidates: validCandidates,
                    goal: goalView,
                    into: aliasedCosts
                )
            ) { error in
                guard case JepaError.invalidArgument = error else {
                    return XCTFail("Expected invalidArgument for aliased score buffers, got \(error)")
                }
            }
        }
    }

    // MARK: - Lifetimes & Concurrency

    func testContextKeepsModelAliveAndSupportsConcurrency() throws {
        let dir = Self.sampleDir
        let modelURL = try requireFixtureModel(in: dir)
        let pixels = try readFloat32File(dir.appendingPathComponent("pixels.bin"))
        let states = try readFloat32File(dir.appendingPathComponent("states.bin"))

        // Drop the local Model binding immediately; Context must keep Model alive until deinit.
        func makeDetachedContext() throws -> Context {
            let temporaryModel = try Model(path: modelURL.path)
            return try temporaryModel.makeContext(device: "CPU", threads: 1)
        }

        let detachedContext = try makeDetachedContext()
        let encoded = try detachedContext.encode(pixels: pixels)
        assertFP32Close(encoded, states[...], label: "detached context encode")

        // Concurrent calls on the same Context must serialize safely.
        let iterations = 8
        let resultsLock = NSLock()
        var errors = [Error]()
        var outputs = [[Float]]()

        DispatchQueue.concurrentPerform(iterations: iterations) { _ in
            do {
                let out = try detachedContext.encode(pixels: pixels)
                resultsLock.lock()
                outputs.append(out)
                resultsLock.unlock()
            } catch {
                resultsLock.lock()
                errors.append(error)
                resultsLock.unlock()
            }
        }

        XCTAssertTrue(errors.isEmpty, "Concurrent calls on one Context failed: \(errors)")
        XCTAssertEqual(outputs.count, iterations)
        for output in outputs {
            assertFP32Close(output, states[...], label: "serialized context encode")
        }

        // Separate contexts sharing a single Model must also run safely in parallel.
        let sharedModel = try Model(path: modelURL.path)
        let contexts = try (0..<4).map { _ in try sharedModel.makeContext(device: "CPU", threads: 1) }
        var parallelErrors = [Error]()
        var parallelOutputs = [[Float]]()

        DispatchQueue.concurrentPerform(iterations: contexts.count) { idx in
            do {
                let out = try contexts[idx].encode(pixels: pixels)
                resultsLock.lock()
                parallelOutputs.append(out)
                resultsLock.unlock()
            } catch {
                resultsLock.lock()
                parallelErrors.append(error)
                resultsLock.unlock()
            }
        }

        XCTAssertTrue(parallelErrors.isEmpty, "Parallel contexts sharing one Model failed: \(parallelErrors)")
        XCTAssertEqual(parallelOutputs.count, contexts.count)
        for output in parallelOutputs {
            assertFP32Close(output, states[...], label: "parallel context encode")
        }
    }
}
