// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=aarch64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck %s --check-prefix=OUTSIDE

// CHECK-DAG: @_ZN1N2v11vE = {{.*}}global i32 1
// CHECK-DAG: define {{.*}}void @_ZN1N2v11fEv()
// CHECK-DAG: define {{.*}}@_ZN1N2v11CC2Ei(
// CHECK-DAG: define {{.*}}i32 @_Z3usev()

// OUTSIDE-NOT: @_ZN1N1

namespace N {
inline namespace v1 {
void f();
extern int v;
struct C {
  int x;
  C(int);
};
}  // namespace v1
}  // namespace N

void N::f() {}
int N::v = 1;
N::C::C(int x) : x(x) {}

int use() {
  N::f();
  N::C c{2};
  return N::v + c.x;
}
