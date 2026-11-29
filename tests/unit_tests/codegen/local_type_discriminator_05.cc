// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

template <typename R> struct P {
  template <typename T> P& Bind(T) { return *this; }
};

int f(bool b) {
  struct Base { int c; };
  if (b) {
    struct A : Base {};
    P<A>{}.Bind(&A::c);
    return 1;
  }
  struct A : Base {};
  P<A>{}.Bind(&A::c);
  return 0;
}

// CHECK-DAG: define internal ptr @_ZN1PIZ1fbE1AE4BindIMZ1fbE4BaseiEERS1_T_(
// CHECK-DAG: define internal ptr @_ZN1PIZ1fbE1A_0E4BindIMZ1fbE4BaseiEERS1_T_(
