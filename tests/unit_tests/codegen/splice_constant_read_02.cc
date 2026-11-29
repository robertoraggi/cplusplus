// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm %s -o - | %filecheck %s

const int k = 3;

int global() { return ([:^^k:]); }

// CHECK-LABEL: define {{.*}}i32 @_Z6globalv(
// CHECK-NOT: @_ZL1k
// CHECK: store i32 3,
// CHECK: ret i32
