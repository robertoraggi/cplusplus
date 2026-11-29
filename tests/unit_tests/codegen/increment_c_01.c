// RUN: %cxx --target=arm64-apple-macosx -O1 -emit-llvm %s -o - | %filecheck %s

enum seq { first, second };

struct coder {
  enum seq sequence;
};

// CHECK-LABEL: define void @advance(
// CHECK: %[[V:.*]] = load i32, ptr %0
// CHECK: %[[N:.*]] = add i32 %[[V]], 1
// CHECK: store i32 %[[N]], ptr %0
void advance(struct coder* c) { ++c->sequence; }
