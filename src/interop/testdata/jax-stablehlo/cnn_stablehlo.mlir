module @jit_cnn attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<1x4x4x1xf32>) -> (tensor<1x2x2x2xf32> {jax.result_info = "result"}) {
    %cst = stablehlo.constant dense<[[[[-0.217126116, 0.19946909]], [[0.056595698, -0.301258951]], [[-0.115720049, 0.330287308]]], [[[-0.485335857, -0.0857825279]], [[0.253187239, -0.173348084]], [[-0.135777235, -0.0189417936]]], [[[0.298277915, -0.127780393]], [[-0.0887963921, -0.086870253]], [[4.411860e-01, 0.437357217]]]]> : tensor<3x3x1x2xf32>
    %cst_0 = stablehlo.constant dense<[0.100405388, 0.0386186391]> : tensor<2xf32>
    %0 = stablehlo.convolution(%arg0, %cst) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<1x4x4x1xf32>, tensor<3x3x1x2xf32>) -> tensor<1x4x4x2xf32>
    %1 = stablehlo.broadcast_in_dim %cst_0, dims = [3] : (tensor<2xf32>) -> tensor<1x1x1x2xf32>
    %2 = stablehlo.broadcast_in_dim %1, dims = [0, 1, 2, 3] : (tensor<1x1x1x2xf32>) -> tensor<1x4x4x2xf32>
    %3 = stablehlo.add %0, %2 : tensor<1x4x4x2xf32>
    %4 = call @relu(%3) : (tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32>
    %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %5 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<f32>
    %6 = "stablehlo.reduce_window"(%4, %5) <{base_dilations = array<i64: 1, 1, 1, 1>, padding = dense<0> : tensor<4x2xi64>, window_dilations = array<i64: 1, 1, 1, 1>, window_dimensions = array<i64: 1, 2, 2, 1>, window_strides = array<i64: 1, 2, 2, 1>}> ({
    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
      %7 = stablehlo.maximum %arg1, %arg2 : tensor<f32>
      stablehlo.return %7 : tensor<f32>
    }) : (tensor<1x4x4x2xf32>, tensor<f32>) -> tensor<1x2x2x2xf32>
    return %6 : tensor<1x2x2x2xf32>
  }
  func.func private @relu(%arg0: tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<1x4x4x2xf32>
    %1 = stablehlo.maximum %arg0, %0 : tensor<1x4x4x2xf32>
    return %1 : tensor<1x4x4x2xf32>
  }
}
