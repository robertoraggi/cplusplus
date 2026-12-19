// RUN: %cxx --target=aarch64-linux-gnu -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s

void declaresNarrow() { void select(int); }
void select(double);
void callsSelect() { select(1); }

// CHECK-LABEL: define {{.*}}@_Z11callsSelectv(
// CHECK: call void @_Z6selectd(double
// CHECK-NOT: @_Z6selecti
