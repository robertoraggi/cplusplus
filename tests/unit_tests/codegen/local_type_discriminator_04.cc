// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

template <typename T> int id() { return sizeof(T); }

template <bool B> inline int f() {
  if constexpr (B) {
    struct A { int a; };
    return id<A>();
  }
  struct A { long b; };
  return id<A>();
}

int use() { return f<false>(); }

// CHECK: define linkonce_odr i32 @_Z2idIZ1fILb0EEivE1A_0Eiv()
