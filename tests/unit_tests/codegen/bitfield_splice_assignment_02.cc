// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-ir %s -o - | %filecheck %s

struct S {
  int a : 3;
  int b : 5;
};

void increment(S& s) { ++(s.[:^^S::a:]); }

// CHECK-LABEL: cxx.func @_Z9incrementR1S(
// CHECK: cxx.bitfield.load
// CHECK: cxx.bitfield.store
// CHECK-NOT: cxx.store
// CHECK: cxx.return
