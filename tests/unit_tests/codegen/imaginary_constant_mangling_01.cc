// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,ARM64
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,X86

// CHECK-DAG: define {{.*}}@_Z1fIdEDTplfp_LCd0000000000000000_3ff0000000000000EET_(
// CHECK-DAG: define {{.*}}@_Z1gIiEDTplfp_LCi0_2EET_(
// CHECK-DAG: define {{.*}}@_Z1hIfEDTmlfp_LCf00000000_3fc00000EET_(
// CHECK-DAG: define {{.*}}@_Z1kImEDTplfp_LCm0_16EET_(
// ARM64-DAG: define {{.*}}@_Z1qIeEDTplfp_LCe0000000000000000_3ff0000000000000EET_(
// X86-DAG: define {{.*}}@_Z1qIeEDTplfp_LCe00000000000000000000_3fff8000000000000000EET_(

template <class T>
auto f(T t) -> decltype(t + 1.0i) {
  return t + 1.0i;
}

template <class T>
auto g(T t) -> decltype(t + 2i) {
  return t + 2i;
}

template <class T>
auto h(T t) -> decltype(t * 1.5if) {
  return t * 1.5if;
}

template <class T>
auto k(T t) -> decltype(t + 0x10uli) {
  return t + 0x10uli;
}

template <class T>
auto q(T t) -> decltype(t + 1.0il) {
  return t + 1.0il;
}

void use() {
  f(1.0);
  g(1);
  h(2.0f);
  k(3ul);
  q(1.0L);
}
