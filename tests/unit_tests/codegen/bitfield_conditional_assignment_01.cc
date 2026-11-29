// RUN: %cxx -toolchain macos -emit-ir %s -o - | %filecheck %s

struct S {
  int a : 3;
  int b : 5;
};

void assign(S& s, bool c) { (c ? s.a : s.b) = 5; }

// CHECK-LABEL: cxx.func @_Z6assignR1Sb(
// CHECK: cxx.bitfield.store {{.*}}bit_offset = 0 : i32, bit_width = 3 : i32
// CHECK: cxx.bitfield.store {{.*}}bit_offset = 3 : i32, bit_width = 5 : i32
