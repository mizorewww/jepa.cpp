import Foundation
import Jepa
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

private struct SmokeError: Error, CustomStringConvertible {
    let message: String

    init(_ message: String) {
        self.message = message
    }

    var description: String {
        message
    }
}

private struct CLIOptions {
    let modelPath: String
    let device: String
    let threads: Int
    let explicitFixturesDir: String?
}

private func writeStderr(_ text: String) {
    var line = text + "\n"
    line.withUTF8 { buf in
        if let base = buf.baseAddress {
            _ = write(STDERR_FILENO, base, buf.count)
        }
    }
}

private func usageText(program: String) -> String {
    "usage: \(program) <model.gguf> [--device <name>] [--threads <n>] [--fixtures <dir>]"
}

private func parseCLI(arguments: [String]) -> Result<CLIOptions, SmokeError> {
    let program = arguments.first ?? "jepa-smoke"
    var modelPath: String?
    var device = "CPU"
    var threads = 2
    var explicitFixturesDir: String?

    var index = 1
    while index < arguments.count {
        let arg = arguments[index]
        switch arg {
        case "--device":
            guard index + 1 < arguments.count else {
                return .failure(SmokeError(usageText(program: program)))
            }
            device = arguments[index + 1]
            index += 2
        case "--threads":
            guard index + 1 < arguments.count, let value = Int(arguments[index + 1]) else {
                return .failure(SmokeError(usageText(program: program)))
            }
            threads = value
            index += 2
        case "--fixtures":
            guard index + 1 < arguments.count else {
                return .failure(SmokeError(usageText(program: program)))
            }
            explicitFixturesDir = arguments[index + 1]
            index += 2
        default:
            if arg.hasPrefix("-") || modelPath != nil {
                return .failure(SmokeError(usageText(program: program)))
            }
            modelPath = arg
            index += 1
        }
    }

    guard let resolvedModelPath = modelPath else {
        return .failure(SmokeError(usageText(program: program)))
    }
    return .success(
        CLIOptions(
            modelPath: resolvedModelPath,
            device: device,
            threads: threads,
            explicitFixturesDir: explicitFixturesDir
        )
    )
}

private func readFloat32File(at url: URL) throws -> [Float] {
    let data: Data
    do {
        data = try Data(contentsOf: url)
    } catch {
        throw SmokeError("failed to read fixture file \(url.path): \(error.localizedDescription)")
    }
    guard !data.isEmpty, data.count % MemoryLayout<UInt32>.stride == 0 else {
        throw SmokeError("invalid float32 fixture size (\(data.count) bytes): \(url.path)")
    }
    let count = data.count / MemoryLayout<UInt32>.stride
    var values = [Float]()
    values.reserveCapacity(count)
    data.withUnsafeBytes { raw in
        for i in 0..<count {
            let offset = i * 4
            let bits =
                UInt32(raw[offset])
                | (UInt32(raw[offset + 1]) << 8)
                | (UInt32(raw[offset + 2]) << 16)
                | (UInt32(raw[offset + 3]) << 24)
            values.append(Float(bitPattern: bits))
        }
    }
    return values
}

private func compareFP32(
    name: String,
    actual: [Float],
    reference: ArraySlice<Float>,
    atol: Float = 1e-4,
    rtol: Float = 1e-4
) throws {
    guard actual.count == reference.count else {
        throw SmokeError("\(name) size mismatch: got \(actual.count), expected \(reference.count)")
    }
    guard !actual.isEmpty else {
        throw SmokeError("\(name) comparison received empty array")
    }

    var worstAbs: Float = 0
    var worstIndex = 0
    let refStart = reference.startIndex

    for i in 0..<actual.count {
        let got = actual[i]
        let expected = reference[refStart + i]
        guard got.isFinite, expected.isFinite else {
            throw SmokeError("\(name) non-finite value at \(i) (\(got) vs \(expected))")
        }
        let err = abs(got - expected)
        if err > worstAbs {
            worstAbs = err
            worstIndex = i
        }
        let limit = atol + rtol * abs(expected)
        if err > limit {
            throw SmokeError(
                "\(name) mismatch at \(i): got \(got), expected \(expected) " +
                "(abs=\(err), limit=\(limit))"
            )
        }
    }

    let gotWorst = actual[worstIndex]
    let refWorst = reference[refStart + worstIndex]
    print("\(name) max_abs=\(worstAbs) at \(worstIndex) (\(gotWorst) vs \(refWorst))")
}

private func argmin(_ values: [Float]) -> Int {
    var bestIndex = 0
    for i in 1..<values.count {
        if values[i] < values[bestIndex] {
            bestIndex = i
        }
    }
    return bestIndex
}

private func hasAnySiblingFixtures(in dir: URL, hasPredictor: Bool) -> Bool {
    let fm = FileManager.default
    var names = ["pixels.bin", "states.bin"]
    if hasPredictor {
        names.append(contentsOf: ["actions.bin", "trajectory.bin", "candidates.bin", "scores.bin", "short.bin"])
    }
    return names.contains { name in
        fm.fileExists(atPath: dir.appendingPathComponent(name).path)
    }
}

private func validateFixtures(
    model: Model,
    fixtureDir: URL,
    device: String,
    threads: Int
) throws {
    let fm = FileManager.default
    let cfg = model.config
    let ctx = try model.makeContext(device: device, threads: threads)

    let pixels = try readFloat32File(at: fixtureDir.appendingPathComponent("pixels.bin"))
    let states = try readFloat32File(at: fixtureDir.appendingPathComponent("states.bin"))

    let encoded = try ctx.encode(pixels: pixels)
    try compareFP32(name: "encode", actual: encoded, reference: states[...])

    let itemCount = try cfg.inputElementCount()
    let dim = Int(cfg.dim)
    guard pixels.count >= itemCount, states.count >= dim else {
        throw SmokeError("encoder fixture is smaller than a single input/state item")
    }
    let single = try ctx.encode(pixels: pixels[0..<itemCount])
    try compareFP32(name: "single", actual: single, reference: states[0..<dim])

    do {
        _ = try ctx.encode(pixels: pixels.dropLast())
        throw SmokeError("encode unexpectedly accepted invalid pixel count")
    } catch is JepaError {
        // Expected validation failure.
    }

    guard cfg.hasPredictor else {
        return
    }

    let actions = try readFloat32File(at: fixtureDir.appendingPathComponent("actions.bin"))
    let trajectory = try readFloat32File(at: fixtureDir.appendingPathComponent("trajectory.bin"))
    let candidates = try readFloat32File(at: fixtureDir.appendingPathComponent("candidates.bin"))
    let scores = try readFloat32File(at: fixtureDir.appendingPathComponent("scores.bin"))

    let actionDim = Int(cfg.actionDim)
    let history = Int(cfg.history)
    guard states.count % dim == 0, states.count >= (history + 1) * dim else {
        throw SmokeError("unexpected states fixture length \(states.count) for history=\(history), dim=\(dim)")
    }
    guard actions.count % actionDim == 0 else {
        throw SmokeError("unexpected actions fixture length \(actions.count) for action_dim=\(actionDim)")
    }
    let actionSteps = actions.count / actionDim
    let horizon = actionSteps - (history - 1)
    guard horizon >= 1 else {
        throw SmokeError("actions fixture too short for history=\(history)")
    }
    guard trajectory.count == (history + horizon) * dim else {
        throw SmokeError("unexpected trajectory fixture length \(trajectory.count)")
    }
    guard !scores.isEmpty, candidates.count == scores.count * horizon * actionDim else {
        throw SmokeError("unexpected candidates/scores fixture dimensions")
    }

    let initial = states[0 ..< history * dim]
    let goal = states[history * dim ..< (history + 1) * dim]
    let past = actions[0 ..< (history - 1) * actionDim]

    let rolled = try ctx.rollout(states: initial, actions: actions)
    try compareFP32(name: "trajectory", actual: rolled, reference: trajectory[...])

    let costs = try ctx.score(
        states: initial,
        past: past,
        candidates: candidates,
        goal: goal,
        horizon: horizon
    )
    try compareFP32(name: "score", actual: costs, reference: scores[...])
    guard argmin(costs) == argmin(scores) else {
        throw SmokeError("candidate ordering changed: got best=\(argmin(costs)), expected \(argmin(scores))")
    }

    let shortURL = fixtureDir.appendingPathComponent("short.bin")
    if fm.fileExists(atPath: shortURL.path) {
        let shortRef = try readFloat32File(at: shortURL)
        guard shortRef.count % dim == 0, shortRef.count >= 2 * dim else {
            throw SmokeError("unexpected short.bin length \(shortRef.count)")
        }
        let shortHorizon = shortRef.count / dim - 1
        guard actions.count >= shortHorizon * actionDim else {
            throw SmokeError("actions fixture too short for short.bin horizon \(shortHorizon)")
        }
        let shortPath = try ctx.rollout(
            states: states[0..<dim],
            actions: actions[0 ..< shortHorizon * actionDim]
        )
        try compareFP32(name: "short", actual: shortPath, reference: shortRef[...])
    }

    // Verify H=1 batched scoring (omitted past actions) matches serial single-history rollouts.
    var serialCosts = [Float]()
    serialCosts.reserveCapacity(scores.count)
    let perCandidate = horizon * actionDim
    for i in 0..<scores.count {
        let candSlice = candidates[(i * perCandidate) ..< ((i + 1) * perCandidate)]
        let traj = try ctx.rollout(states: states[0..<dim], actions: candSlice)
        let finalOffset = horizon * dim
        var sqDist: Float = 0
        for j in 0..<dim {
            let delta = traj[finalOffset + j] - goal[goal.startIndex + j]
            sqDist += delta * delta
        }
        serialCosts.append(sqDist)
    }
    let shortScores = try ctx.score(
        states: states[0..<dim],
        candidates: candidates,
        goal: goal,
        horizon: horizon
    )
    try compareFP32(name: "score_h1", actual: shortScores, reference: serialCosts[...])

    if history > 1 {
        do {
            _ = try ctx.score(
                states: initial,
                candidates: candidates,
                goal: goal,
                horizon: horizon
            )
            throw SmokeError("score unexpectedly accepted missing past actions for H=\(history)")
        } catch is JepaError {
            // Expected validation failure.
        }
    }
}

private func run() -> Int32 {
    let options: CLIOptions
    switch parseCLI(arguments: CommandLine.arguments) {
    case let .success(parsed):
        options = parsed
    case let .failure(usage):
        writeStderr(usage.message)
        return 2
    }

    do {
        let model = try Model(path: options.modelPath)
        let cfg = model.config
        print(
            "image_size=\(cfg.imageSize) patch_size=\(cfg.patchSize) dim=\(cfg.dim) " +
            "depth=\(cfg.depth) heads=\(cfg.heads) cls=\(cfg.cls) " +
            "action_dim=\(cfg.actionDim) history=\(cfg.history) " +
            "pred_depth=\(cfg.predDepth) pred_heads=\(cfg.predHeads)"
        )

        let modelURL = URL(fileURLWithPath: options.modelPath, isDirectory: false)
        let fixtureDir: URL?
        if let explicit = options.explicitFixturesDir {
            fixtureDir = URL(fileURLWithPath: explicit, isDirectory: true)
        } else {
            let siblingDir = modelURL.deletingLastPathComponent()
            fixtureDir = hasAnySiblingFixtures(in: siblingDir, hasPredictor: cfg.hasPredictor)
                ? siblingDir
                : nil
        }

        if let fixtureDir {
            try validateFixtures(
                model: model,
                fixtureDir: fixtureDir,
                device: options.device,
                threads: options.threads
            )
        }
        return 0
    } catch {
        writeStderr("\(error)")
        return 1
    }
}

exit(run())
