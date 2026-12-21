// Copyright © 2026 Apple Inc.

import Foundation
import PackagePlugin

/// Compiles the Metal kernels of `Cmlx` into `default.metallib` when the
/// build system does not compile them.
///
/// The default build system of SwiftPM (Swift Build) and Xcode compile the
/// `.metal` files of `Source/Cmlx/mlx-generated/metal` themselves: they give
/// the files to this plugin as resources of the target, and they put the
/// compiled library in the resource bundle of `Cmlx`. The native build system
/// of SwiftPM (`--build-system native`) does not compile Metal files: it gives
/// this plugin no `.metal` file, and without this plugin its build has no
/// shader library, so the first GPU operation fails with "Failed to load the
/// default metallib".
///
/// Thus the plugin does nothing when the target lists a `.metal` file. Else it
/// compiles each kernel into an `.air` file and links the files into
/// `default.metallib`, with the flags of the CMake build of mlx
/// (`mlx/backend/metal/kernels/CMakeLists.txt`). The build system puts the
/// library in the resource bundle of `Cmlx` (`mlx-swift_Cmlx.bundle`), where
/// `load_default_library` finds it.
///
/// The native build system builds for this Mac only, so the plugin compiles
/// for macOS.
@main
struct MetalShaders: BuildToolPlugin {

    /// The folder of the Metal kernels, relative to the folder of the target.
    static let kernelFolder = "mlx-generated/metal"

    /// The path extension of a Metal source file.
    static let metalExtension = "metal"

    /// The path extension of a Metal header file.
    static let headerExtension = "h"

    /// The path extension of a compiled kernel.
    static let airExtension = "air"

    /// The name of the library that `load_default_library` looks for in the
    /// resource bundle of `Cmlx`.
    static let libraryName = "default.metallib"

    /// The tool that runs the Metal compiler of the active developer folder.
    static let xcrun = URL(fileURLWithPath: "/usr/bin/xcrun")

    /// The SDK and the compiler that `xcrun` runs.
    static let compilerArguments = ["-sdk", "macosx", "metal"]

    /// The oldest macOS of the package, which sets the Metal language version.
    static let deploymentTarget = "-mmacosx-version-min=14.0"

    /// The flags of each kernel: those of the CMake build of mlx, with no
    /// fast math, which changes the results of the kernels.
    static let kernelFlags = [
        "-x", metalExtension, "-fno-fast-math", "-Wno-c++17-extensions", "-Wno-c++20-extensions",
        deploymentTarget,
    ]

    func createBuildCommands(context: PluginContext, target: Target) async throws -> [Command] {
        guard let module = target as? SourceModuleTarget else { return [] }
        if module.sourceFiles.contains(where: { $0.url.pathExtension == Self.metalExtension }) {
            return []
        }
        let folder = target.directoryURL.appending(path: Self.kernelFolder, directoryHint: .isDirectory)
        let files = Self.files(in: folder)
        let kernels = files.filter { $0.pathExtension == Self.metalExtension }
        let headers = files.filter { $0.pathExtension == Self.headerExtension }
        guard !kernels.isEmpty else {
            Diagnostics.error("MetalShaders: no .\(Self.metalExtension) file in \(folder.path)")
            return []
        }
        let output = context.pluginWorkDirectoryURL
        let compiled = kernels.map { kernel in
            (kernel, output.appending(path: Self.airName(of: kernel, in: folder)))
        }
        let library = output.appending(path: Self.libraryName)
        return compiled.map { kernel, air in
            .buildCommand(
                displayName: "Compiling Metal kernel \(kernel.lastPathComponent)",
                executable: Self.xcrun,
                arguments: Self.compilerArguments + Self.kernelFlags + ["-c", kernel.path, "-o", air.path],
                inputFiles: [kernel] + headers,
                outputFiles: [air])
        } + [
            .buildCommand(
                displayName: "Linking \(Self.libraryName)",
                executable: Self.xcrun,
                arguments: Self.compilerArguments + [Self.deploymentTarget] + compiled.map { $0.1.path } + [
                    "-o", library.path,
                ],
                inputFiles: compiled.map { $0.1 },
                outputFiles: [library])
        ]
    }

    /// Each file in `folder` and its subfolders, in a fixed order.
    ///
    /// - Parameter folder: The folder of the kernels.
    /// - Returns: The files.
    static func files(in folder: URL) -> [URL] {
        let enumerator = FileManager.default.enumerator(
            at: folder, includingPropertiesForKeys: [.isRegularFileKey])
        let urls = (enumerator?.allObjects as? [URL]) ?? []
        return
            urls
            .filter { (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true }
            .sorted { $0.path < $1.path }
    }

    /// The name of the compiled file of `kernel`: its path in `folder`, with
    /// `_` in place of each `/`, so two kernels of the same name in two
    /// subfolders do not write the same file.
    ///
    /// - Parameters:
    ///   - kernel: The `.metal` file.
    ///   - folder: The folder of the kernels.
    /// - Returns: The file name, with the `.air` extension.
    static func airName(of kernel: URL, in folder: URL) -> String {
        let root = folder.standardizedFileURL.path + "/"
        let relative = kernel.standardizedFileURL.deletingPathExtension().path
            .replacingOccurrences(of: root, with: "")
        return relative.replacingOccurrences(of: "/", with: "_") + "." + airExtension
    }
}
