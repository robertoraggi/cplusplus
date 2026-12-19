// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=wasm32-wasi -emit-llvm %s -o - | %filecheck %s

template <class T>
struct A;

template <>
struct A<int> {
  template <class U>
  void member(U);
  template <class U>
  operator U();
  template <class U>
  struct Nested {
    void member(U);
    operator U();
  };
};

template <class U>
void A<int>::member(U) {}
template <class U>
A<int>::operator U() {
  return U();
}
template <class U>
void A<int>::Nested<U>::member(U) {}
template <class U>
A<int>::Nested<U>::operator U() {
  return U();
}

template <>
void A<int>::member(int) {}
template <>
A<int>::operator short() {
  return 1;
}

int use(A<int> a, A<int>::Nested<int> n) {
  a.member(1L);
  n.member(1);
  return static_cast<long>(a) + static_cast<int>(n);
}

// CHECK-DAG: define {{(dso_local )?(noundef )?}}{{void|ptr}} @_ZN1AIiE6memberIiEEvT_(
// CHECK-DAG: define {{(dso_local )?(noundef )?(signext )?}}i16 @_ZN1AIiEcvT_IsEEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZN1AIiE6memberIlEEvT_(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZN1AIiEcvT_IlEEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZN1AIiE6NestedIiE6memberEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZN1AIiE6NestedIiEcviEv(
