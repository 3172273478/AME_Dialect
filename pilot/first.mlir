// C is the output matrix. A and B are inputs. C starts with 1 in each cell.
module {
  func.func @ame_case(%c: memref<4x4xi32>, %a: memref<4x4xi32>, %b: memref<4x4xi32>) {
    ame.mma.w.mm %c, %a, %b : memref<4x4xi32>, memref<4x4xi32>, memref<4x4xi32>
    return
  }
}
