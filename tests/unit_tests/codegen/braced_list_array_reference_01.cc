// RUN: %cxx -std=c++20 --target=x86_64-linux-gnu -emit-llvm -O0 %s -o %t
// RUN: %filecheck %s < %t
// RUN: %filecheck --check-prefix=NOZERO %s < %t

int read(int (&&)[]);
int read(int (&)[2]);

int test() { return read({7, 9}); }

// CHECK-LABEL: define{{.*}} @_Z4testv(
// CHECK: [[TEMP:%.*]] = alloca [2 x i32]
// CHECK: store i32 7,
// CHECK: store i32 9,
// CHECK: call i32 @_Z4readOA_i(ptr [[TEMP]])

// NOZERO-NOT: alloca [0 x
