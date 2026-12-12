module @jit_shapes_fn attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<2x4x3xf32>, %arg1: tensor<6x2x12xf32>) -> (tensor<6x2x12xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<2x4x3xf32>) -> tensor<2x3x4xf32>
    %1 = stablehlo.reshape %0 : (tensor<2x3x4xf32>) -> tensor<2x12xf32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [1, 2] : (tensor<2x12xf32>) -> tensor<3x2x12xf32>
    %3 = stablehlo.concatenate %2, %2, dim = 0 : (tensor<3x2x12xf32>, tensor<3x2x12xf32>) -> tensor<6x2x12xf32>
    %4 = stablehlo.add %3, %arg1 : tensor<6x2x12xf32>
    return %4 : tensor<6x2x12xf32>
  }
}
