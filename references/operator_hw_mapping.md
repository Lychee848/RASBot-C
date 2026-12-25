# Operator → Hardware Unit Mapping

Maps torch_npu operators to the hardware units they primarily exercise.
This mapping is used by the explorer to target specific faulty units.

## Mapping Methodology

Operators are classified based on their computational characteristics:
- **CUBE**: Matrix multiply-accumulate operations, convolutions, and other systolic-array computations
- **VECTOR**: Element-wise operations, reductions, and vectorized arithmetic
- **SCALAR**: Scalar-tensor operations, indexing, and control-flow-like operations
- **L1/L2**: Operations whose primary bottleneck is L1 or L2 cache bandwidth
- **MTE**: Memory Transfer Engine — data movement operations (copy, transpose, reshape)

An operator may exercise multiple hardware units; the primary unit is listed first.

---

## CUBE Operators

Matrix multiplication and convolution operations that use the CUBE systolic array:

| Operator | Alias/Path | Notes |
|----------|-----------|-------|
| `torch_npu.matmul` | `torch.matmul` | Primary CUBE consumer |
| `torch_npu.bmm` | `torch.bmm` | Batch matrix multiply |
| `torch_npu.baddbmm` | `torch.baddbmm` | Batch add + matmul |
| `torch_npu.conv2d` | `torch.conv2d` | 2D convolution |
| `torch_npu.conv3d` | `torch.conv3d` | 3D convolution |
| `torch_npu.conv_transpose2d` | - | Transposed convolution |
| `torch_npu.linear` | `torch.nn.functional.linear` | Fully connected |
| `torch_npu.addmm` | `torch.addmm` | Add + matmul |
| `torch_npu.mm` | `torch.mm` | Matrix multiply (2D only) |

## VECTOR Operators

Element-wise and reduction operations using the VECTOR unit:

| Operator | Alias/Path | Notes |
|----------|-----------|-------|
| `torch_npu.add` | `torch.add` | Element-wise addition |
| `torch_npu.sub` | `torch.sub` | Element-wise subtraction |
| `torch_npu.mul` | `torch.mul` | Element-wise multiplication |
| `torch_npu.div` | `torch.div` | Element-wise division |
| `torch_npu.relu` | `torch.relu` | ReLU activation |
| `torch_npu.gelu` | `torch.nn.functional.gelu` | GELU activation |
| `torch_npu.silu` | `torch.nn.functional.silu` | SiLU/Swish activation |
| `torch_npu.tanh` | `torch.tanh` | Tanh activation |
| `torch_npu.sigmoid` | `torch.sigmoid` | Sigmoid activation |
| `torch_npu.softmax` | `torch.softmax` | Softmax |
| `torch_npu.layer_norm` | `torch.nn.functional.layer_norm` | Layer normalization |
| `torch_npu.batch_norm` | `torch.nn.functional.batch_norm` | Batch normalization |
| `torch_npu.sum` | `torch.sum` | Reduction sum |
| `torch_npu.mean` | `torch.mean` | Reduction mean |
| `torch_npu.max` | `torch.max` | Reduction max |
| `torch_npu.min` | `torch.min` | Reduction min |
| `torch_npu.argmax` | `torch.argmax` | Argmax |
| `torch_npu.sqrt` | `torch.sqrt` | Square root |
| `torch_npu.exp` | `torch.exp` | Exponential |
| `torch_npu.log` | `torch.log` | Natural logarithm |
| `torch_npu.pow` | `torch.pow` | Power |
| `torch_npu.abs` | `torch.abs` | Absolute value |
| `torch_npu.sin` | `torch.sin` | Sine |
| `torch_npu.cos` | `torch.cos` | Cosine |

## SCALAR Operators

Scalar-tensor and indexing operations:

| Operator | Alias/Path | Notes |
|----------|-----------|-------|
| `torch_npu.index_select` | `torch.index_select` | Index selection |
| `torch_npu.index_add` | `torch.index_add` | Indexed addition |
| `torch_npu.scatter` | `torch.scatter` | Scatter |
| `torch_npu.gather` | `torch.gather` | Gather |
| `torch_npu.where` | `torch.where` | Conditional selection |
| `torch_npu.clamp` | `torch.clamp` | Value clamping |
| `torch_npu.masked_fill` | `torch.masked_fill` | Masked fill |

## MTE Operators

Memory Transfer Engine — data movement and layout operations:

| Operator | Alias/Path | Notes |
|----------|-----------|-------|
| `torch_npu.copy` | `torch.copy` | Tensor copy |
| `torch_npu.transpose` | `torch.transpose` | Transpose |
| `torch_npu.permute` | `torch.permute` | Dimension permutation |
| `torch_npu.reshape` | `torch.reshape` | Reshape |
| `torch_npu.view` | `torch.view` | View |
| `torch_npu.cat` | `torch.cat` | Concatenation |
| `torch_npu.split` | `torch.split` | Split |
| `torch_npu.chunk` | `torch.chunk` | Chunk |
| `torch_npu.slice` | `torch.slice` | Slice |

## L1/L2 Intensive Operators

Operations where cache bandwidth is the primary bottleneck:

| Operator | Alias/Path | Notes |
|----------|-----------|-------|
| `torch_npu.flash_attention` | - | Flash attention (large intermediate tensors) |
| `torch_npu.scaled_dot_product_attention` | - | SDPA |
| `torch_npu.sort` | `torch.sort` | Sorting (large working set) |
| `torch_npu.topk` | `torch.topk` | Top-K selection |
| `torch_npu.unique` | `torch.unique` | Unique elements |

---

## Update Log

| Date | Change |
|------|--------|
| 2026-06-08 | Initial operator-to-HW mapping created |

---

## How to Update

1. When `operator_discovery.py` finds new operators in torch_npu, classify them by computational pattern
2. When a machine reveals an operator triggers faults in an unexpected hardware unit, update the mapping
3. When MindCluster-AscendNPUBurn's `ascend_npu_burn/` adds new test operators, add them to the appropriate category
