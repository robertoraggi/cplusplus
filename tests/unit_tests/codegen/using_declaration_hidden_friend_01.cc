// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=wasm32-wasi -emit-llvm %s -o - | %filecheck %s

namespace ns {
template <class T>
void exchange(T&, T&) {}

template <class T>
struct N {
  friend void exchange(N&, N&) {}
};
}  // namespace ns

template <class T>
void exchangeInTemplate(T& a, T& b) {
  using ns::exchange;
  exchange(a, b);
}

void callsTemplate(int& a, int& b) { exchangeInTemplate(a, b); }

void callsFriend(ns::N<int>& a, ns::N<int>& b) { exchangeInTemplate(a, b); }

void callsInLambda(int& a, int& b) {
  [](auto& x, auto& y) {
    using ns::exchange;
    exchange(x, y);
  }(a, b);
}

// CHECK-DAG: define {{.*}}void @_Z18exchangeInTemplateIiEvRT_S1_(
// CHECK-DAG: call void @_ZN2ns8exchangeIiEEvRT_S2_(
// CHECK-DAG: define {{.*}}void @_Z18exchangeInTemplateIN2ns1NIiEEEvRT_S4_(
// CHECK-DAG: call void @_ZN2ns8exchangeERNS_1NIiEES2_(
// CHECK-DAG: define {{.*}}void @_ZN2ns8exchangeIiEEvRT_S2_(
