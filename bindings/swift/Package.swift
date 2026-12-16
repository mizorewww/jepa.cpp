// swift-tools-version: 5.9
import Foundation
import PackageDescription

let packageDir = URL(fileURLWithPath: #filePath, isDirectory: false)
    .deletingLastPathComponent()
let repoRoot = packageDir
    .deletingLastPathComponent()
    .deletingLastPathComponent()
let includeDir = repoRoot.appendingPathComponent("include", isDirectory: true).path

let fm = FileManager.default
#if os(macOS)
let preferredLibNames = ["libjepa.dylib", "libjepa.a"]
#else
let preferredLibNames = ["libjepa.so", "libjepa.a"]
#endif

let rawLibDir = ProcessInfo.processInfo.environment["JEPA_LIB_DIR"]
let libDir: String
if let rawLibDir, !rawLibDir.isEmpty {
    if rawLibDir.hasPrefix("/") {
        libDir = rawLibDir
    } else {
        libDir = repoRoot.appendingPathComponent(rawLibDir, isDirectory: true).standardizedFileURL.path
    }
} else {
    let defaultBuild = repoRoot.appendingPathComponent("build", isDirectory: true)
    let candidates = [
        defaultBuild,
        defaultBuild.appendingPathComponent("src", isDirectory: true),
        defaultBuild.appendingPathComponent("Release", isDirectory: true),
        defaultBuild.appendingPathComponent("Debug", isDirectory: true),
    ]
    let found = candidates.first { dir in
        preferredLibNames.contains { name in
            fm.fileExists(atPath: dir.appendingPathComponent(name).path)
        }
    }
    libDir = (found ?? defaultBuild).path
}

let resolvedLibPath: String? = preferredLibNames
    .map { URL(fileURLWithPath: libDir, isDirectory: true).appendingPathComponent($0).path }
    .first { fm.fileExists(atPath: $0) }

let cIncludeSettings: [SwiftSetting] = [
    .unsafeFlags(["-Xcc", "-I\(includeDir)"])
]
// Pass the concrete library path when found so case-insensitive filesystems (macOS APFS)
// cannot confuse `-ljepa` with SwiftPM's own `libJepa.a` product archive.
let jepaLinkerSettings: [LinkerSetting]
if let resolvedLibPath {
    jepaLinkerSettings = [
        .unsafeFlags([resolvedLibPath, "-Xlinker", "-rpath", "-Xlinker", libDir])
    ]
} else {
    jepaLinkerSettings = [
        .linkedLibrary("jepa"),
        .unsafeFlags(["-L\(libDir)", "-Xlinker", "-rpath", "-Xlinker", libDir])
    ]
}

let package = Package(
    name: "Jepa",
    products: [
        .library(name: "Jepa", targets: ["Jepa"]),
        .executable(name: "jepa-smoke", targets: ["jepa-smoke"]),
    ],
    targets: [
        .systemLibrary(name: "CJepa"),
        .target(
            name: "Jepa",
            dependencies: ["CJepa"],
            swiftSettings: cIncludeSettings,
            linkerSettings: jepaLinkerSettings
        ),
        .executableTarget(
            name: "jepa-smoke",
            dependencies: ["Jepa"],
            swiftSettings: cIncludeSettings
        ),
        .testTarget(
            name: "JepaTests",
            dependencies: ["Jepa"],
            swiftSettings: cIncludeSettings
        ),
    ]
)
