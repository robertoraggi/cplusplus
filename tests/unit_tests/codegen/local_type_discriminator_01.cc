// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

template <typename T> struct P {
  static int id() { return sizeof(T); }
};

int f(bool b) {
  if (b) {
    struct A { int x; };
    return P<A>::id();
  }
  struct A { long y; char z; };
  return P<A>::id();
}

// CHECK-DAG: define internal i32 @_ZN1PIZ1fbE1AE2idEv()
// CHECK-DAG: define internal i32 @_ZN1PIZ1fbE1A_0E2idEv()
