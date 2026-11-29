// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

template <typename T> int id() { return sizeof(T); }

inline int f() {
  typedef struct { int a; } T1;
  union { int u1; float u2; };
  enum { e0 } x0;
  auto l = [] { return 1; };
  struct { int d; } x2;
  return id<T1>() + id<decltype(x0)>() + id<decltype(l)>() +
         id<decltype(x2)>() + u1;
}

int use() { return f(); }

// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvE2T1Eiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvEUt1_Eiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvEUlvE_Eiv()
// CHECK-DAG: define linkonce_odr i32 @_Z2idIZ1fvEUt2_Eiv()
