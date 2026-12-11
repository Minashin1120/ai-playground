// Plans MatMul(A, W_2D) + Add(bias_1D) -> 2D Gemm rewrites used by the FP16 ONNX converter.
package com.minashin1120.aiplayground.data

internal class OnnxFp16GemmNodeInfo(
    val opType: String,
    val inputs: List<String>,
    val outputs: List<String>,
)

internal class OnnxFp16GemmPlan(
    val inputA: String,
    val weightB: String,
    val biasC: String,
    val finalOut: String,
    val kDim: Long,
    val nDim: Long,
)

internal class OnnxFp16GemmFusionResult(
    val planByMatMulIndex: Map<Int, OnnxFp16GemmPlan>,
    val skippedAddIndices: Set<Int>,
    val shapeKDims: List<Long>,
    val shapeNDims: List<Long>,
)

internal object OnnxFp16GemmFusion {
    private const val ONNX_DTYPE_FLOAT = 1

    // Identify adjacent dynamic MatMul(A, W_2D) + Add(bias_1D) pairs where the MatMul output
    // has a single consumer. Rewriting them to Reshape([-1, K]) -> Gemm(A2d, W_2D, bias_1D) -> Reshape
    // flattens 3D/4D batched MatMuls (e.g. SwinUNet [5184, 36, C] where M=36 wastes 44% tile padding
    // and reloads weights 5184 times) into packed 2D GEMM with fused bias addition.
    fun plan(
        nodes: List<OnnxFp16GemmNodeInfo>,
        nodeIsStatic: BooleanArray,
        initDims: Map<String, List<Long>>,
        initDtypes: Map<String, Int>,
        staticUsedFloatInits: Set<String>,
    ): OnnxFp16GemmFusionResult {
        val consumerCounts = HashMap<String, Int>(nodes.size * 2)
        for (meta in nodes) {
            for (inp in meta.inputs) {
                if (inp.isNotEmpty()) {
                    consumerCounts[inp] = (consumerCounts[inp] ?: 0) + 1
                }
            }
        }
        val planByMatMulIndex = HashMap<Int, OnnxFp16GemmPlan>()
        val skippedAddIndices = HashSet<Int>()
        val neededKDims = LinkedHashSet<Long>()
        val neededNDims = LinkedHashSet<Long>()
        var scanIdx = 0
        while (scanIdx + 1 < nodes.size) {
            if (!nodeIsStatic[scanIdx] && !nodeIsStatic[scanIdx + 1]) {
                val mm = nodes[scanIdx]
                val add = nodes[scanIdx + 1]
                if (mm.opType == "MatMul" && mm.inputs.size == 2 && mm.outputs.size == 1 &&
                    add.opType == "Add" && add.inputs.size == 2 && add.outputs.size == 1
                ) {
                    val inA = mm.inputs[0]
                    val weightB = mm.inputs[1]
                    val mmOut = mm.outputs[0]
                    val wDims = initDims[weightB]
                    val wDt = initDtypes[weightB]
                    if (wDt == ONNX_DTYPE_FLOAT && wDims != null && wDims.size == 2 &&
                        wDims[0] > 0L && wDims[1] > 0L &&
                        weightB !in staticUsedFloatInits &&
                        consumerCounts[mmOut] == 1 &&
                        (add.inputs[0] == mmOut || add.inputs[1] == mmOut)
                    ) {
                        val biasC = if (add.inputs[0] == mmOut) add.inputs[1] else add.inputs[0]
                        val bDims = initDims[biasC]
                        val bDt = initDtypes[biasC]
                        if (bDt == ONNX_DTYPE_FLOAT && bDims != null && bDims.size == 1 &&
                            bDims[0] == wDims[1] &&
                            biasC !in staticUsedFloatInits &&
                            inA.isNotEmpty()
                        ) {
                            planByMatMulIndex[scanIdx] = OnnxFp16GemmPlan(
                                inputA = inA,
                                weightB = weightB,
                                biasC = biasC,
                                finalOut = add.outputs[0],
                                kDim = wDims[0],
                                nDim = wDims[1],
                            )
                            skippedAddIndices.add(scanIdx + 1)
                            neededKDims.add(wDims[0])
                            neededNDims.add(wDims[1])
                            scanIdx += 2
                            continue
                        }
                    }
                }
            }
            scanIdx += 1
        }
        return OnnxFp16GemmFusionResult(
            planByMatMulIndex = planByMatMulIndex,
            skippedAddIndices = skippedAddIndices,
            shapeKDims = neededKDims.toList(),
            shapeNDims = neededNDims.toList(),
        )
    }
}
