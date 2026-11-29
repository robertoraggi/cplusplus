// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

template <typename T> int id() { return sizeof(T); }

inline int* f() {
  { struct v { int a; }; (void)id<v>(); }
  static int v = 0;
  { struct v { long b; }; (void)id<v>(); }
  return &v;
}

int* use() { return f(); }

// CHECK-DAG: @_ZZ1fvE1v = linkonce_odr global i32 0
// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvE1vEiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvE1v_0Eiv()
