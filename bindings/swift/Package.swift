// swift-tools-version: 5.9
import Foundation
import PackageDescription

let packageDir = URL(fileURLWithPath: #filePath, isDirectory: false)
    .deletingLastPathComponent()
let repoRoot = packageDir
    .deletingLastPathComponent()
    .deletingLastPathComponent()
let includeDir = repoRoot.appendingPathComponent("include", isDirectory: true).path

let rawLibDir = ProcessInfo.processInfo.environment["JEPA_LIB_DIR"]
let libDir: String
if let rawLibDir, !rawLibDir.isEmpty {
    libDir = rawLibDir.hasPrefix("/")
        ? rawLibDir
        : repoRoot.appendingPathComponent(rawLibDir, isDirectory: true).standardizedFileURL.path
} else {
    libDir = repoRoot.appendingPathComponent("build", isDirectory: true).path
}

let package = Package(
    name: "JepaSmoke",
    targets: [
        .systemLibrary(name: "CJepa"),
        .executableTarget(
            name: "jepa-smoke",
            dependencies: ["CJepa"],
            swiftSettings: [
                .unsafeFlags(["-Xcc", "-I\(includeDir)"])
            ],
            linkerSettings: [
                .linkedLibrary("jepa"),
                .unsafeFlags(["-L\(libDir)", "-Xlinker", "-rpath", "-Xlinker", libDir])
            ]
        ),
    ]
)
