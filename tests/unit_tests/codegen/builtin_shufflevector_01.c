// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s

typedef __attribute__((vector_size(16))) int v4i;
typedef __attribute__((vector_size(8))) int v2i;

// CHECK-LABEL: define <4 x i32> @dynamic(
// CHECK: %[[MASK:[0-9]+]] = and <4 x i32> %{{.*}}, splat (i32 3)
// CHECK: extractelement <4 x i32> %[[MASK]], i64 0
// CHECK: %[[LANE:[0-9]+]] = extractelement <4 x i32> %{{.*}}, i64 %{{[0-9]+}}
// CHECK: insertelement <4 x i32> {{.*}}, i32 %[[LANE]], i64 0

// CHECK-LABEL: define <4 x i32> @mixed(
// CHECK: shufflevector <4 x i32> %{{.*}}, <4 x i32> %{{.*}}, <4 x i32> <i32 0, i32 4, i32 poison, i32 7>

// CHECK-LABEL: define <2 x i32> @low(
// CHECK: shufflevector <4 x i32> %{{.*}}, <4 x i32> %{{.*}}, <2 x i32> <i32 0, i32 1>

// CHECK-LABEL: define <4 x i32> @reverse(
// CHECK: shufflevector <4 x i32> %{{.*}}, <4 x i32> %{{.*}}, <4 x i32> <i32 3, i32 2, i32 1, i32 0>

v4i reverse(v4i a) { return __builtin_shufflevector(a, a, 3, 2, 1, 0); }
v2i low(v4i a) { return __builtin_shufflevector(a, a, 0, 1); }
v4i mixed(v4i a, v4i b) { return __builtin_shufflevector(a, b, 0, 4, -1, 7); }
v4i dynamic(v4i a, v4i mask) { return __builtin_shufflevector(a, mask); }
