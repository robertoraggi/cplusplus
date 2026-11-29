// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm %s -o - | %filecheck %s

struct S {
  static const int m = 5;
};

int member(S s) { return s.[:^^S::m:]; }

// CHECK-LABEL: define {{.*}}i32 @_Z6member1S(
// CHECK-NOT: @_ZN1S1mE
// CHECK: store i32 5,
// CHECK: ret i32
