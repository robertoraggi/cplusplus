// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=aarch64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}

// CHECK-DAG: @_ZN1A1nE = weak_odr {{.*}}constant i32 5
// CHECK-DAG: @_ZN1U1nE = weak_odr {{.*}}constant i32 6
// CHECK-DAG: @_ZN1P1nE = linkonce_odr {{.*}}constant i32 8
// CHECK-DAG: @_ZN1BIiE1nE = linkonce_odr {{.*}}constant i32 5
// CHECK-DAG: @_ZN1C1vIiEE = linkonce_odr {{.*}}constant i32 7

struct A {
  static constexpr int n = 5;
};
constexpr int A::n;

struct U {
  static constexpr int n = 6;
};
constexpr int U::n;

struct P {
  static constexpr int n = 8;
};

template <class T>
struct B {
  static constexpr int n = 5;
};
template <class T>
constexpr int B<T>::n;

struct C {
  template <class T>
  static constexpr int v = 7;
};
template <class T>
constexpr int C::v;

const int* use() {
  static const int* const addresses[] = {&A::n, &P::n, &B<int>::n,
                                         &C::v<int>};
  return addresses[0];
}
