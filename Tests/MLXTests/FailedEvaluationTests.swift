// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

/// A read of an array whose evaluation failed gives zeros to a caller that handles the error.
///
/// Without that the read uses a null pointer, or evaluates the graph again beside the evaluations
/// of other threads. Both stop the process, thus also this test bundle.
@Suite struct FailedEvaluationTests {

    /// An array of ones after a kernel that Metal cannot build.
    private static func failing(_ shape: [Int]) -> MLXArray {
        MLXFast.metalKernel(
            name: "failing", inputNames: ["input"], outputNames: ["output"],
            source: "this is not a kernel;")(
                [MLXArray.ones(shape)], grid: (1, 1, 1), threadGroup: (1, 1, 1),
                outputShapes: [shape], outputDTypes: [.float32])[0]
    }

    /// The result of `body`, which must report an MLX error.
    private static func reading<R>(_ body: () -> R) -> R {
        var result: R?
        #expect(throws: MLXError.self) { try withError { result = body() } }
        return result!
    }

    @Test func everyReadGivesZeros() {
        #expect(Self.reading { Self.failing([1]).item(Float.self) } == 0)
        #expect(Self.reading { Self.failing([1]).asType(Int32.self).item(Int.self) } == 0)
        #expect(
            Self.reading { Self.failing([2, 3]).asArray(Float.self) } == [0, 0, 0, 0, 0, 0])
        for access in [MLXArray.AccessMethod.copy, .noCopyIfContiguous, .noCopy] {
            #expect(
                Self.reading { Self.failing([2]).asData(access: access).data } == Data(count: 8))
        }
    }

    @Test func aFailedReadLeavesTheEvaluationsOfOtherThreadsAlone() async {
        await withTaskGroup(of: Void.self) { group in
            for thread in 0 ..< 4 {
                group.addTask {
                    for step in 0 ..< 50 {
                        if thread == 0 {
                            _ = Self.reading { Self.failing([1]).item(Float.self) }
                        } else {
                            #expect((MLXArray.ones([64]) * step).sum().item(Int.self) == 64 * step)
                        }
                    }
                }
            }
        }
    }
}
