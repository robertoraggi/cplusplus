// RUN: %cxx -target x86_64-linux -std=c++20 -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,VOID
// RUN: %cxx -target aarch64-linux -std=c++20 -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,VOID
// RUN: %cxx -target arm64-apple-macosx -std=c++20 -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,THIS
// RUN: %cxx -target wasm32-wasi -std=c++20 -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,THIS

struct X {
  X();
};

struct A {
  A(int);
};

struct B : A {
  using A::A;
};

struct C : virtual B {
  using B::B;
  X x;
};

struct D : C {
  using C::C;
};

void use() {
  C c(0);
  D d(0);
}

struct V {
  V();
  V(int);
};

struct W : virtual V {
  using V::V;
};

int argument();

struct Omitted : W {
  Omitted();
};

Omitted::Omitted() : W(argument()) {}

// CHECK-DAG: define linkonce_odr {{.*}}@_ZN1DCI11AEi(ptr {{.*}}, i32 {{.*}})
// CHECK-DAG: define linkonce_odr {{.*}}@_ZN1CCI11AEi(ptr {{.*}}, i32 {{.*}})
// VOID-DAG: define linkonce_odr {{.*}}void @_ZN1CCI21AEi(ptr {{[^,]*}}, ptr {{[^,]*}})
// THIS-DAG: define linkonce_odr ptr @_ZN1CCI21AEi(ptr {{[^,]*}}, ptr {{[^,]*}})
// CHECK-DAG: call {{.*}}@_ZN1CCI21AEi(ptr {{[^,]*}}, ptr {{.*}}@_ZTT1D, {{i64 8|i32 4}}))
// CHECK-DAG: define linkonce_odr {{.*}}@_ZN1BCI21AEi(ptr {{.*}}, i32 {{.*}})
// VOID-DAG: define linkonce_odr {{.*}}void @_ZN1WCI21VEi(ptr {{[^,]*}}, ptr {{[^,]*}})
// THIS-DAG: define linkonce_odr ptr @_ZN1WCI21VEi(ptr {{[^,]*}}, ptr {{[^,]*}})
// CHECK-NOT: @_Z8argumentv
