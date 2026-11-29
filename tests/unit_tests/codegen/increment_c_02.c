// RUN: %cxx --target=arm64-apple-macosx -O1 -emit-llvm %s -o - | %filecheck %s

enum seq { first, second };

// CHECK-LABEL: define i32 @retreat(
// CHECK: %[[V:.*]] = load i32, ptr %0
// CHECK: %[[N:.*]] = add i32 %[[V]], -1
// CHECK: store i32 %[[N]], ptr %0
// CHECK: ret i32 %[[N]]
enum seq retreat(enum seq* s) { return --*s; }
