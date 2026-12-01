// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import XCTest

/// Runs the Metal kernels that MLX builds from source at run time (JIT) and
/// checks them against a CPU reference.
///
/// `xcodebuild` cannot catch a stale `Source/Cmlx/mlx-generated` after an
/// `mlx` bump: the Metal sources there are compiled only when a kernel is
/// first used. These tests sweep the shapes that select each quantized matmul
/// route (qmv, qmv_mma, int8 NAX, NAX split-K, qmm split-K, qmm, qvm, qvm
/// split-K), plus gather_qmm, SDPA, and GPU/CPU stream hand-offs (the fence
/// kernels when `MLX_METAL_FAST_SYNCH=1`).
class MetalJITSmokeTests: XCTestCase {

    /// Evaluate on the GPU, turning any MLX error (including a failed JIT
    /// library build) into a test failure instead of a crash.
    private func gpuEval(_ label: String, _ body: () -> MLXArray) -> MLXArray? {
        do {
            return try withError {
                let y = body()
                try checkedEval(y)
                return y
            }
        } catch {
            XCTFail("\(label): \(error)")
            return nil
        }
    }

    private func assertClose(
        _ label: String, _ actual: MLXArray, _ expected: MLXArray, tolerance: Float
    ) {
        let a = actual.asType(.float32, stream: .cpu)
        let e = expected.asType(.float32, stream: .cpu)
        let scale = max(MLX.max(abs(e), stream: .cpu).item(Float.self), 1)
        let err = MLX.max(abs(a - e, stream: .cpu), stream: .cpu).item(Float.self)
        XCTAssertLessThanOrEqual(err / scale, tolerance, "\(label): relative error \(err / scale)")
    }

    private struct QuantSpec {
        let mode: QuantizationMode
        let groupSize: Int
        let bits: Int
    }

    private let quantSpecs = [
        QuantSpec(mode: .affine, groupSize: 64, bits: 4),
        QuantSpec(mode: .affine, groupSize: 64, bits: 8),
        QuantSpec(mode: .affine, groupSize: 128, bits: 6),
        QuantSpec(mode: .mxfp4, groupSize: 32, bits: 4),
        QuantSpec(mode: .nvfp4, groupSize: 16, bits: 4),
        QuantSpec(mode: .mxfp8, groupSize: 32, bits: 8),
    ]

    func testQuantizedMatmulRoutes() {
        MLXRandom.seed(11)
        // M values cross the qmv / qmv_mma / NAX split-K / qmm boundaries.
        let ms = [1, 4, 12, 16, 24, 32, 64, 256, 512]
        let nks = [(512, 4096), (4096, 1024), (2048, 2048)]

        for spec in quantSpecs {
            for (n, k) in nks {
                let w = MLXRandom.normal([n, k], stream: .cpu) * 0.05
                let (wq, scales, biases) = quantized(
                    w, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode,
                    stream: .cpu)
                let wdq = dequantized(
                    wq, scales: scales, biases: biases, groupSize: spec.groupSize,
                    bits: spec.bits, mode: spec.mode, stream: .cpu)

                for dtype in [DType.float16, .bfloat16] {
                    for m in ms {
                        let label =
                            "qmm \(spec.mode) b\(spec.bits) g\(spec.groupSize) \(dtype) M\(m) N\(n) K\(k)"
                        let x = MLXRandom.normal([m, k], stream: .cpu)
                        let expected = matmul(
                            x, wdq.transposed(stream: .cpu), stream: .cpu)
                        guard
                            let y = gpuEval(
                                label,
                                {
                                    quantizedMatmul(
                                        x.asType(dtype), wq,
                                        scales: spec.mode == .affine
                                            ? scales.asType(dtype) : scales,
                                        biases: biases?.asType(dtype), transpose: true,
                                        groupSize: spec.groupSize, bits: spec.bits,
                                        mode: spec.mode)
                                })
                        else { continue }
                        assertClose(label, y, expected, tolerance: 3e-2)
                    }
                }
            }
        }
    }

    func testQuantizedVectorMatmulRoutes() {
        MLXRandom.seed(12)
        // transpose: false selects qvm, and qvm_splitk for a large K.
        for spec in quantSpecs.filter({ $0.mode == .affine }) {
            for (k, n) in [(512, 512), (16384, 512)] {
                let w = MLXRandom.normal([k, n], stream: .cpu) * 0.05
                let (wq, scales, biases) = quantized(
                    w, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode,
                    stream: .cpu)
                let wdq = dequantized(
                    wq, scales: scales, biases: biases, groupSize: spec.groupSize,
                    bits: spec.bits, mode: spec.mode, stream: .cpu)
                for m in [1, 8, 64] {
                    let label = "qvm b\(spec.bits) g\(spec.groupSize) M\(m) K\(k) N\(n)"
                    let x = MLXRandom.normal([m, k], stream: .cpu)
                    let expected = matmul(x, wdq, stream: .cpu)
                    guard
                        let y = gpuEval(
                            label,
                            {
                                quantizedMatmul(
                                    x.asType(.float16), wq,
                                    scales: spec.mode == .affine ? scales.asType(.float16) : scales,
                                    biases: biases?.asType(.float16), transpose: false,
                                    groupSize: spec.groupSize, bits: spec.bits)
                            })
                    else { continue }
                    assertClose(label, y, expected, tolerance: 3e-2)
                }
            }
        }
    }

    func testGatherQuantizedMatmul() {
        MLXRandom.seed(13)
        let experts = 8
        let (n, k) = (512, 1024)
        for spec in quantSpecs {
            let w = MLXRandom.normal([experts, n, k], stream: .cpu) * 0.05
            let (wq, scales, biases) = quantized(
                w, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode, stream: .cpu)
            let wdq = dequantized(
                wq, scales: scales, biases: biases, groupSize: spec.groupSize,
                bits: spec.bits, mode: spec.mode, stream: .cpu)

            for (tokens, sorted) in [(1, false), (4, false), (64, true), (256, true)] {
                let label =
                    "gather_qmm \(spec.mode) b\(spec.bits) tokens\(tokens) sorted=\(sorted)"
                var idx = MLXRandom.randInt(0 ..< experts, [tokens], stream: .cpu)
                    .asType(.uint32)
                if sorted {
                    idx = MLX.sorted(idx, stream: .cpu)
                }
                let x = MLXRandom.normal([tokens, 1, k], stream: .cpu)
                let expected = matmul(
                    x, take(wdq, idx, axis: 0, stream: .cpu).transposed(0, 2, 1, stream: .cpu),
                    stream: .cpu)
                guard
                    let y = gpuEval(
                        label,
                        {
                            gatherQuantizedMatmul(
                                x.asType(.float16), wq,
                                scales: spec.mode == .affine ? scales.asType(.float16) : scales,
                                biases: biases?.asType(.float16), rhsIndices: idx,
                                transpose: true, groupSize: spec.groupSize, bits: spec.bits,
                                mode: spec.mode, sortedIndices: sorted)
                        })
                else { continue }
                assertClose(label, y, expected, tolerance: 3e-2)
            }
        }
    }

    private func referenceAttention(
        _ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float, causal: Bool
    ) -> MLXArray {
        // q: [B, Hq, L, D], k/v: [B, Hkv, S, D]
        let hq = q.dim(1)
        let hkv = k.dim(1)
        let rep = hq / hkv
        let kr = repeated(k, count: rep, axis: 1, stream: .cpu)
        let vr = repeated(v, count: rep, axis: 1, stream: .cpu)
        var scores = matmul(q * scale, kr.transposed(0, 1, 3, 2, stream: .cpu), stream: .cpu)
        if causal {
            let l = q.dim(2)
            let s = k.dim(2)
            let qi = MLXArray(Int32(s - l) ..< Int32(s)).reshaped([l, 1])
            let ki = MLXArray(Int32(0) ..< Int32(s)).reshaped([1, s])
            scores = MLX.where(
                qi .>= ki, scores, MLXArray(-Float.infinity), stream: .cpu)
        }
        return matmul(softmax(scores, axis: -1, stream: .cpu), vr, stream: .cpu)
    }

    func testScaledDotProductAttention() {
        MLXRandom.seed(14)
        // L=1 and small L take the vector / split kernels; large L the steel
        // (and NAX) attention kernels.
        let cases: [(l: Int, s: Int, d: Int, causal: Bool)] = [
            (1, 512, 64, false), (1, 4096, 128, false), (1, 1024, 256, false),
            (8, 1024, 128, false), (16, 2048, 128, true),
            (512, 512, 64, true), (1024, 1024, 128, true), (256, 256, 256, false),
        ]
        for c in cases {
            for dtype in [DType.float16, .bfloat16] {
                let label = "sdpa L\(c.l) S\(c.s) D\(c.d) causal=\(c.causal) \(dtype)"
                let q = MLXRandom.normal([1, 8, c.l, c.d], stream: .cpu)
                let k = MLXRandom.normal([1, 2, c.s, c.d], stream: .cpu)
                let v = MLXRandom.normal([1, 2, c.s, c.d], stream: .cpu)
                let scale = 1 / Float(c.d).squareRoot()
                let expected = referenceAttention(q, k, v, scale: scale, causal: c.causal)
                guard
                    let y = gpuEval(
                        label,
                        {
                            MLXFast.scaledDotProductAttention(
                                queries: q.asType(dtype), keys: k.asType(dtype),
                                values: v.asType(dtype), scale: scale,
                                mask: c.causal ? .causal : .none)
                        })
                else { continue }
                assertClose(label, y, expected, tolerance: 3e-2)
            }
        }
    }

    /// Chains GPU and CPU stream work inside one graph so the evaluation has
    /// to synchronize across streams (the fence kernels under
    /// `MLX_METAL_FAST_SYNCH=1`).
    func testCrossStreamHandOff() {
        MLXRandom.seed(15)
        let a = MLXRandom.normal([256, 256], stream: .cpu)
        let b = MLXRandom.normal([256, 256], stream: .cpu)
        let expected = (matmul(a, b, stream: .cpu) + 1) * 2 - 3

        for i in 0 ..< 20 {
            let label = "cross-stream iteration \(i)"
            guard
                let y = gpuEval(
                    label,
                    {
                        let g1 = matmul(a, b, stream: .gpu)
                        let c1 = MLX.add(g1, MLXArray(Float(1)), stream: .cpu)
                        let g2 = MLX.multiply(c1, MLXArray(Float(2)), stream: .gpu)
                        return MLX.subtract(g2, MLXArray(Float(3)), stream: .cpu)
                    })
            else { continue }
            assertClose(label, y, expected, tolerance: 1e-3)
        }
    }
}
