// Copyright © 2026 Apple Inc.

import Foundation
import Testing

@testable import MLX

/// Holds the build to its contract: each build of the package gives the GPU
/// device the compiled Metal shader library (`default.metallib`).
///
/// The device loads the library when it is made, at the first GPU operation.
/// When no build step made the library, or the device does not find it, the
/// load gives "Failed to load the default metallib". `withError` makes that
/// error a test failure, not a stop of the test process.
///
/// The production change that makes these tests fail: a build system that
/// does not compile `Source/Cmlx/mlx-generated/metal` (the native build system
/// of SwiftPM before the `MetalShaders` plugin), or a library that the probes
/// of `load_default_library` do not find (a native `swift test` before the
/// probe of the `.xctest` layout).
@Suite("Metal shader library")
struct MetalLibraryTests {

    /// An addition on the GPU makes the device, and thus loads the library.
    @Test func gpuAdditionLoadsTheShaderLibrary() throws {
        let sum = try withError {
            let sum = MLXArray([1, 2, 3] as [Float]) + 1
            try checkedEval(sum)
            return sum
        }

        #expect(sum.asArray(Float.self) == [2, 3, 4])
    }

    /// `rmsNorm` runs a kernel that only the compiled library holds
    /// (`rms_norm.metal`); MLX does not make it from source at run time.
    @Test func rmsNormRunsAKernelOfTheCompiledLibrary() throws {
        let values: [Float] = [3, 4]
        let weight = MLXArray([1, 1] as [Float])
        let normalized = try withError {
            let normalized = MLXFast.rmsNorm(MLXArray(values), weight: weight, eps: 0)
            try checkedEval(normalized)
            return normalized
        }
        let rms = ((values.map { $0 * $0 }.reduce(0, +)) / Float(values.count)).squareRoot()

        #expect(allClose(normalized, MLXArray(values.map { $0 / rms })).item(Bool.self))
    }
}
