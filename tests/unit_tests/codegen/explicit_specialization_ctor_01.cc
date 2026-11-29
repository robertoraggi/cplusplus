// RUN: %cxx -emit-llvm -S %s -o - | %filecheck %s

template <typename T>
struct Box {
  T value;
};

struct S {
  int value = 0;

  template <typename T>
  S(const Box<T>& box);
};

template <>
S::S(const Box<int>& box);

template <>
S::S(const Box<int>& box) : value(box.value + 1) {}

int make(const Box<int>& box) {
  S s(box);
  return s.value;
}

// CHECK: @_ZN1SC1IiEERK3BoxIT_E = alias {{.*}}@_ZN1SC2IiEERK3BoxIT_E
// CHECK-LABEL: define {{.*}}@_Z4makeRK3BoxIiE(
// CHECK: call {{.*}}@_ZN1SC1IiEERK3BoxIT_E(
// CHECK-LABEL: define {{.*}}@_ZN1SC2IiEERK3BoxIT_E(
