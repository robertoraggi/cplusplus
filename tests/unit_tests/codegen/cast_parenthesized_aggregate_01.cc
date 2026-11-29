// RUN: %cxx --target=arm64-apple-macosx -std=c++20 -emit-llvm %s -o - | %filecheck %s

struct Point {
  int x;
  int y;
};

// CHECK-LABEL: define i64 @_Z6castedi(
// CHECK: getelementptr {{.*}}, i32 0, i32 0
// CHECK: store i32 %{{.*}}, ptr %{{.*}}, align 4
// CHECK: getelementptr {{.*}}, i32 0, i32 1
// CHECK: call void @llvm.memset.p0.i64(ptr %{{.*}}, i8 0, i64 4, i1 false)
Point casted(int x) { return (Point)x; }
