// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx15.0 -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=aarch64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}

namespace {
extern int hidden;
}

template <class T>
struct S {
  static int x;
  static const int c;
};

struct D {
  template <class T>
  static int m;
  template <class T>
  static const int k;
};

template <class T>
extern int e;
template <class T>
extern const int ec;
template <class T>
extern thread_local int et;

extern int weakone __attribute__((weak));

int use() {
  return hidden + S<int>::x + S<int>::c + D::m<int> + D::k<int> + e<int> +
         ec<int> + et<int> + weakone;
}

// CHECK-DAG: @_ZN12_GLOBAL__N_16hiddenE = external global i32
// CHECK-DAG: @_ZN1SIiE1xE = external global i32
// CHECK-DAG: @_ZN1SIiE1cE = external constant i32
// CHECK-DAG: @_ZN1D1mIiEE = external global i32
// CHECK-DAG: @_ZN1D1kIiEE = external constant i32
// CHECK-DAG: @_Z1eIiE = external global i32
// CHECK-DAG: @_Z2ecIiE = external constant i32
// CHECK-DAG: @_Z2etIiE = external thread_local global i32
// CHECK-DAG: @weakone = extern_weak global i32
