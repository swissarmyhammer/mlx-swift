// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

/// The ops of a compiled function's trace run on the task-local default stream
/// (`Device.withDefaultDevice`, `Stream.withNewDefaultStream`), and the backend
/// keeps its traces per thread.  These tests trace a function on the CPU, then
/// call it on the GPU on the same thread, and expect the GPU call to get the
/// GPU result rather than to replay the CPU trace.
@Suite
struct CompileDefaultStreamTests {

    /// Seed of the inputs.  Every thread draws the same inputs from it.
    private static let seed: UInt64 = 7

    /// Shape of each input: enough elements that some of them round
    /// differently in the CPU and the GPU sigmoid.
    private static let shape = [64, 64]

    /// `silu(g) * u`.  The float32 sigmoid of the CPU and the GPU differ in
    /// the last bits, so a CPU trace run for a GPU call shows in the result.
    @Sendable
    private static func siluProduct(_ g: MLXArray, _ u: MLXArray) -> MLXArray {
        g * sigmoid(g) * u
    }

    /// Call `function` on the inputs drawn from ``seed`` and return the bit
    /// patterns of its result.
    private static func bits(of function: (MLXArray, MLXArray) -> MLXArray) -> [UInt32] {
        let keys = MLXRandom.split(key: MLXRandom.key(seed))
        let g = MLXRandom.normal(shape, key: keys.0)
        let u = MLXRandom.normal(shape, key: keys.1)
        return function(g, u).asArray(Float.self).map(\.bitPattern)
    }

    /// Run `body` on a new `Thread`, whose backend compile cache starts
    /// empty, and return its result.
    private static func onNewThread(
        _ body: @escaping @Sendable () -> [UInt32]
    ) async -> [UInt32] {
        await withCheckedContinuation { continuation in
            let thread = Thread { continuation.resume(returning: body()) }
            thread.start()
        }
    }

    @Test(.timeLimit(.minutes(1)), arguments: [true, false])
    func aTraceMadeOnTheCPUIsNotReplayedOnTheGPU(shapeless: Bool) async {
        let compiled = compile(shapeless: shapeless, Self.siluProduct)

        let gpu = await Self.onNewThread { Self.bits(of: compiled) }
        let gpuAfterCPU = await Self.onNewThread {
            _ = Device.withDefaultDevice(.cpu) { Self.bits(of: compiled) }
            return Self.bits(of: compiled)
        }

        #expect(gpuAfterCPU == gpu)
    }
}
