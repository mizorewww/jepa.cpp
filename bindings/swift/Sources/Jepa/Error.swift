import CJepa

/// Errors produced by the `Jepa` Swift wrapper or the underlying `libjepa` C library.
public enum JepaError: Error, Equatable, Sendable, CustomStringConvertible {
    /// An error returned by `libjepa` with its C status code and thread-local message.
    case runtime(code: Int32, message: String)
    /// An invalid argument detected before calling into `libjepa`.
    case invalidArgument(String)

    /// The C return code for runtime errors, or `-1` for Swift-side argument validation errors.
    public var code: Int32 {
        switch self {
        case let .runtime(code, _):
            return code
        case .invalidArgument:
            return -1
        }
    }

    /// A human-readable description of the failure.
    public var message: String {
        switch self {
        case let .runtime(_, message):
            return message
        case let .invalidArgument(message):
            return message
        }
    }

    public var description: String {
        switch self {
        case let .runtime(code, message):
            return "jepa error (\(code)): \(message)"
        case let .invalidArgument(message):
            return "jepa invalid argument: \(message)"
        }
    }
}

internal func lastJepaError() -> String {
    guard let ptr = jepa_error() else {
        return "unknown jepa error"
    }
    let message = String(cString: ptr)
    return message.isEmpty ? "unknown jepa error" : message
}

internal func checkedMultiply(_ lhs: Int, _ rhs: Int, label: String) throws -> Int {
    guard lhs >= 0, rhs >= 0 else {
        throw JepaError.invalidArgument("\(label) dimensions must be non-negative")
    }
    let (result, overflow) = lhs.multipliedReportingOverflow(by: rhs)
    guard !overflow, result >= 0 else {
        throw JepaError.invalidArgument("\(label) size overflow")
    }
    return result
}

internal func checkedAdd(_ lhs: Int, _ rhs: Int, label: String) throws -> Int {
    guard lhs >= 0, rhs >= 0 else {
        throw JepaError.invalidArgument("\(label) dimensions must be non-negative")
    }
    let (result, overflow) = lhs.addingReportingOverflow(rhs)
    guard !overflow, result >= 0 else {
        throw JepaError.invalidArgument("\(label) size overflow")
    }
    return result
}
