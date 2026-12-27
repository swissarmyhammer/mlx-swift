// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MachO
import Testing

/// A compiled function may hold operations on the CPU beside those on the GPU.
/// They run in a process that may not start a C++ compiler, such as an app in
/// the App Sandbox: MLX makes and loads no machine code for them.
@Suite
struct CompileCPUOperationsTests {

    /// A hash of `ids` on the CPU, and a GPU result that reads it.
    @Sendable
    private static func hashThenScale(_ inputs: [MLXArray]) -> [MLXArray] {
        let row = Device.withDefaultDevice(.cpu) {
            ((inputs[0] * 31) ^ 7) % 5
        }
        return [row, square(row + 1) * inputs[1]]
    }

    /// The shared libraries that MLX built with a compiler and loaded: those of
    /// Apple's platforms end in `.dylib`.
    private static var generatedLibraries: [String] {
        (0 ..< _dyld_image_count())
            .compactMap { _dyld_get_image_name($0).map { String(cString: $0) } }
            .filter { $0.hasSuffix(".so") }
    }

    @Test
    func cpuOperationsOfACompiledFunctionLoadNoGeneratedCode() {
        let compiled = compile(Self.hashThenScale)
        let ids = MLXArray([0, 1, 2, 3] as [Int32])
        let scale = MLXArray([1, 2, 3, 4] as [Int32])

        // The second call takes the trace of the first.
        for _ in 0 ..< 2 {
            let results = compiled([ids, scale])
            #expect(results[0].asArray(Int32.self) == [2, 4, 2, 0])
            #expect(results[1].asArray(Int32.self) == [9, 50, 27, 4])
        }

        #expect(Self.generatedLibraries.isEmpty)
    }
}
