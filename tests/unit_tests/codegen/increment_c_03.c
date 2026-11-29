// RUN: %cxx --target=arm64-apple-macosx -O1 -emit-llvm %s -o - | %filecheck %s

// CHECK-LABEL: define {{.*}}i1 @set(
// CHECK: store i8 1, ptr %0
// CHECK: ret i1 true
_Bool set(_Bool* b) { return ++*b; }
