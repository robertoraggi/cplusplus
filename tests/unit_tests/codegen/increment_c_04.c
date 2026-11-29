// RUN: %cxx --target=arm64-apple-macosx -O1 -emit-llvm %s -o - | %filecheck %s

// CHECK-LABEL: define {{.*}}i1 @toggle(
// CHECK: %[[T:.*]] = trunc i8 %{{.*}} to i1
// CHECK: %[[X:.*]] = xor i1 %[[T]], true
// CHECK: ret i1 %[[X]]
_Bool toggle(_Bool* b) { return --*b; }
