// RUN: %cxx -std=c++26 -toolchain wasm32 -emit-llvm %s -o - | %filecheck %s

struct Number {
  int value;
  Number(int);
};

struct Holder {
  [[no_unique_address]] Number number = 3;
  int next = 1;
  Holder() {}
};

Holder holder;

// CHECK: define {{.*}}@_ZN6HolderC2Ev(
// CHECK: call ptr @_ZN6NumberC1Ei(ptr {{.*}}, i32 3)
// CHECK: store i32 1
// CHECK: ret ptr
