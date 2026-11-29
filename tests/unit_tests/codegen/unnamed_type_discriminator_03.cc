// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

template <typename T> int id() { return sizeof(T); }

struct C {
  struct { int a; } m1;
  union { int u; };
  enum { e } m2;
  struct { int b; } m3;
  static int g() {
    return id<decltype(m1)>() + id<decltype(m2)>() + id<decltype(m3)>();
  }
};

int use() { return C::g(); }

// CHECK-DAG: define linkonce_odr i32 @_Z2idIN1CUt_EEiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIN1CUt1_EEiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIN1CUt2_EEiv()
