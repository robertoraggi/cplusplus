// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck %s --check-prefixes=CHECK,MACHO
// RUN: %cxx --target=x86_64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck %s --check-prefixes=CHECK,MACHO
// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s --check-prefixes=CHECK,COMDAT
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s --check-prefixes=CHECK,COMDAT
// RUN: %cxx --target=wasm32-wasip1 -std=c++26 -emit-llvm -S %s -o - | %filecheck %s --check-prefixes=CHECK,COMDAT
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,MACHO %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,MACHO %}
// RUN: %if llvm-clang %{ %llvm_clang --target=aarch64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,COMDAT %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,COMDAT %}
// RUN: %if llvm-clang %{ %llvm_clang --target=wasm32-wasip1 -fvisibility=default -std=c++26 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,COMDAT %}

// CHECK-DAG: @_ZN1N1qE = weak_odr {{.*}}constant %{{.*}}P { i32 9 }
// CHECK-DAG: @_ZN1I1iE = weak_odr {{.*}}constant i32 3
// CHECK-DAG: @_ZN1A1nE = weak_odr {{.*}}constant i32 5
// CHECK-DAG: @_ZN1M1mE = linkonce_odr {{.*}}constant i32 4
// CHECK-DAG: @_ZN1KIiE1pE = linkonce_odr {{.*}}constant %{{.*}}P { i32 7 }
// CHECK-DAG: @_ZN1KIcE1pE = weak_odr {{.*}}constant %{{.*}}P { i32 1 }
// CHECK-DAG: @_ZN1KIcE1sE = {{(dso_local )?}}constant i32 2
// CHECK-DAG: @_ZN1V1vE = {{(dso_local )?}}constant i32 3
// COMDAT-DAG: $_ZN1N1qE = comdat any
// COMDAT-DAG: $_ZN1I1iE = comdat any
// COMDAT-DAG: $_ZN1KIcE1pE = comdat any
// MACHO-NOT: comdat

struct P {
  int x;
};

struct N {
  static const P q;
};
constexpr P N::q{9};

struct I {
  static const int i;
};
constexpr int I::i = 3;

struct A {
  static constexpr int n = 5;
};
constexpr int A::n;

struct M {
  static const int m;
};
inline constexpr int M::m = 4;

struct V {
  static const int v;
};
const int V::v = 3;

template <class T>
struct K {
  static const P p;
  static const int s;
};
template <class T>
constexpr P K<T>::p{7};
template <>
constexpr P K<char>::p{1};
template <>
const int K<char>::s = 2;

const P* useK() { return &K<int>::p; }
const int* useM() { return &M::m; }
