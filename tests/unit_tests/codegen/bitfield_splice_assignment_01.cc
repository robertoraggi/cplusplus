// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-ir %s -o - | %filecheck %s

struct S {
  int a : 3;
  int b : 5;
};

void assign(S& s) { s.[:^^S::b:] = 7; }

// CHECK-LABEL: cxx.func @_Z6assignR1S(
// CHECK-NOT: cxx.bitfield.load
// CHECK: cxx.bitfield.store
// CHECK-NOT: cxx.store
// CHECK: cxx.return
