// RUN: %cxx --target=arm64-apple-macosx -O1 -emit-llvm %s -o - | %filecheck %s

// CHECK-LABEL: define {{.*}}i1 @toggle_after(
// CHECK: %[[T:.*]] = trunc i8 %{{.*}} to i1
// CHECK: xor i1 %[[T]], true
// CHECK: ret i1 %[[T]]
_Bool toggle_after(_Bool* b) { return (*b)--; }
