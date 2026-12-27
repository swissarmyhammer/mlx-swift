// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import Testing

/// An operation that fails gives an array with no contents to a caller that handles the error. The
/// code between the failure and the check for the error goes on with that array, and must get there.
///
/// Without that the code traps in Swift, which stops the process and thus also this test bundle.
@Suite struct FailedOperationTests {

    /// The result of `body` on an array that an operation failed to make. `body` must reach its end,
    /// and the scope must throw the error of the operation.
    private static func afterAFailure<R>(_ body: (MLXArray) -> R) throws -> R {
        var result: R?
        let error = #expect(throws: MLXError.self) {
            try withError {
                result = body(MLXArray.ones([2, 5]) + MLXArray.ones([3, 5]))
            }
        }
        #expect(
            error?.localizedDescription.contains("(2,5)") == true, "\(String(describing: error))")
        return try #require(result)
    }

    @Test func everyAxisHasOneElement() throws {
        try Self.afterAFailure { array in
            #expect(array.shape[0] == 1)
            #expect(array.shape[3] == 1)
            #expect((array.dim(0), array.dim(2), array.dim(-1)) == (1, 1, 1))
            #expect((array.size, array.count) == (1, 1))
            #expect(array.shape.count == array.ndim)
            #expect(array.nbytes == array.itemSize)
        }
    }

    @Test func theShapeTuplesHaveOneElementOnEachAxis() throws {
        try Self.afterAFailure { array in
            #expect(array.shape2 == (1, 1))
            #expect(array.shape3 == (1, 1, 1))
            #expect(array.shape4 == (1, 1, 1, 1))
        }
    }

    @Test func theTypeIsAFloatingPointOne() throws {
        #expect(try Self.afterAFailure { $0.dtype } == .float32)
    }

    @Test func aReadGivesOneZero() throws {
        #expect(try Self.afterAFailure { $0.item(Float.self) } == 0)
        #expect(try Self.afterAFailure { $0.item(Int.self) } == 0)
        #expect(try Self.afterAFailure { $0.asArray(Float.self) } == [0])
        #expect(try Self.afterAFailure { $0.asArray(Int32.self) } == [0])
        #expect(try Self.afterAFailure { $0.asData().data } == Data(count: 4))
    }

    @Test func theDescriptionNamesTheFailure() throws {
        #expect(try Self.afterAFailure { "\($0)" } == "array(failed operation)")
        #expect(try Self.afterAFailure { String(reflecting: $0) } == "array(failed operation)")
    }

    @Test func theArrayCanBeAskedAfterTheScope() throws {
        let array = try Self.afterAFailure { $0 }
        #expect(array.shape[1] == 1)
        #expect("\(array)" == "array(failed operation)")
    }

    @Test func aSubscriptAndAnUpdateGoOn() throws {
        try Self.afterAFailure { array in
            _ = array[0]
            _ = array[0..., -1, .newAxis]
            _ = array[.ellipsis, 0 ..< 1]
            _ = array[MLXArray([0, 1]), 0]
            var array = array
            array[0..., 0] = MLXArray(1)
            array += 1
            let good = MLXArray.zeros([2, 3])
            good[0] = array
        }
    }

    @Test func aListHasItsLength() throws {
        try Self.afterAFailure { array in
            #expect(array.split(parts: 3).count == 3)
            #expect(split(array, parts: 3).count == 3)
            #expect(array.split(indices: [1, 2]).count == 3)
            #expect(split(array, indices: [1, 2]).count == 3)
            #expect(meshGrid([array, array]).count == 2)
            #expect(depends(inputs: [array, array], dependencies: [array]).count == 2)
        }
    }

    @Test func aKernelHasItsOutputs() throws {
        let kernel = MLXFast.metalKernel(
            name: "copies", inputNames: ["x"], outputNames: ["a", "b"],
            source: "a[0] = b[0] = x[0];"
        )
        #expect(
            try Self.afterAFailure {
                kernel(
                    [$0], grid: (1, 1, 1), threadGroup: (1, 1, 1), outputShapes: [[1], [1]],
                    outputDTypes: [.float32, .float32]
                ).count
            } == 2)
    }

    @Test func aCompiledFunctionHasItsResults() throws {
        let list = compile { (arrays: [MLXArray]) in [arrays[0] + 1, arrays[0] * 2, arrays[0]] }
        #expect(try Self.afterAFailure { list([$0]).count } == 3)
        // Also when the function was traced before, and when it fails itself.
        #expect(list([MLXArray(1)]).count == 3)
        #expect(try Self.afterAFailure { list([$0]).count } == 3)
        let failing = compile { (arrays: [MLXArray]) in [arrays[0] + arrays[1], arrays[0]] }
        #expect(
            try Self.afterAFailure { _ in
                failing([MLXArray.ones([2]), MLXArray.ones([3])]).count
            } == 2)
    }

    @Test func aCompiledFunctionKeepsItsStateAfterAFailure() throws {
        var state = MLXArray([1, 2])
        let step = compile(inputs: [state], outputs: [state]) { (arrays: [MLXArray]) in
            state += arrays[0]
            return [state * 2]
        }
        #expect(try Self.afterAFailure { step([$0]).count } == 1)
        #expect(state.asArray(Int32.self) == [1, 2])
        #expect(step([MLXArray(1)])[0].asArray(Int32.self) == [4, 6])
        #expect(state.asArray(Int32.self) == [2, 3])
    }

    @Test func aCustomFunctionAndAMappedOneHaveTheirResults() throws {
        let custom = CustomFunction { Forward { $0 } }
        #expect(try Self.afterAFailure { custom([$0, $0]).count } == 2)
        let mapped = vmap { (array: MLXArray) in array + 1 }
        #expect(try Self.afterAFailure { mapped($0).dim(0) } == 1)
    }
}
