// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s

// CHECK-DAG: @converted = global %"$complex.double" { double 1.000000e+00, double 0.000000e+00 }, align 8
// CHECK-DAG: @parts = global %"$complex.float" { float 2.000000e+00, float 3.000000e+00 }, align 4
// CHECK-DAG: @integer = global %"$complex.int" { i32 7, i32 0 }, align 4
// CHECK-DAG: @member = global %Member { %"$complex.float" { float 1.500000e+00, float 0.000000e+00 }, i32 2 }, align 4
// CHECK-DAG: @elements = global [2 x %"$complex.double"] [%"$complex.double" { double 1.000000e+00, double 0.000000e+00 }, %"$complex.double" { double 2.000000e+00, double 0.000000e+00 }], align 8

_Complex double converted = 1.0f;
_Complex float parts = __builtin_complex(2.0f, 3.0f);
_Complex int integer = 7;
struct Member {
  _Complex float value;
  int count;
} member = {1.5f, 2};
_Complex double elements[2] = {1.0, 2.0};
