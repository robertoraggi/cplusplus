// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

template <typename T> int id() { return sizeof(T); }

int f(bool b) {
  if (b) {
    struct A {
      struct B { int z; };
      static int m() { return 1; }
    };
    return id<A::B>() + A::m();
  }
  struct A {
    struct B { long z; };
    static int m() { return 2; }
  };
  return id<A::B>() + A::m();
}

// CHECK-DAG: define internal i32 @_Z2idIZ1fbEN1A1BEEiv()
// CHECK-DAG: define internal i32 @_Z2idIZ1fbEN1A1BE_0Eiv()
// CHECK-DAG: define internal i32 @_ZZ1fbEN1A1mEv()
// CHECK-DAG: define internal i32 @_ZZ1fbEN1A1mE_0v()
