// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

template <typename T> int id() { return sizeof(T); }

inline int f() {
  struct { int a; } x1;
  struct S {
    struct { int b; } m1;
    struct { int c; } m2;
  };
  struct { int d; } x2;
  return id<decltype(x1)>() + id<decltype(S::m1)>() + id<decltype(S::m2)>() +
         id<decltype(x2)>();
}

int use() { return f(); }

// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvEUt_Eiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvEUt0_Eiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvEN1SUt_EEiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvEN1SUt0_EEiv()
