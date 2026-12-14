// One-operation probe for Buddy v0.1.4: ame.msce32.m
module {
  func.func @probe(%tile: memref<4x4xi32>) {
    %row_bytes = arith.constant 16 : i64
    ame.msce32.m 0, %tile, %row_bytes : memref<4x4xi32>
    return
  }
}
