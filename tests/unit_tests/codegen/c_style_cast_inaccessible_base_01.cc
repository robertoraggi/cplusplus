// RUN: %cxx -toolchain wasm32 -emit-llvm -o - %s | %filecheck %s

struct Pad {
  int pad;
};

struct Base {
  int b;
};

struct Priv : Pad, private Base {
  int d;
};

auto upcast_const(const Priv* p) -> Base* { return (Base*)p; }

auto downcast_const(const Base* p) -> Priv* { return (Priv*)p; }

auto member_to_derived(int Base::* pm) -> int Priv::* {
  return (int Priv::*)pm;
}

auto member_to_base(int Priv::* pm) -> int Base::* { return (int Base::*)pm; }

// CHECK-LABEL: define i32 @_Z14member_to_baseM4Privi(i32 %0)
// CHECK: add i32 {{.*}}, -4

// CHECK-LABEL: define i32 @_Z17member_to_derivedM4Basei(i32 %0)
// CHECK: add i32 {{.*}}, 4

// CHECK-LABEL: define ptr @_Z14downcast_constPK4Base(ptr %0)
// CHECK: getelementptr inbounds i8, ptr {{.*}}, i32 -4

// CHECK-LABEL: define ptr @_Z12upcast_constPK4Priv(ptr %0)
// CHECK: getelementptr inbounds %Priv, ptr {{.*}}, i32 0, i32 1
