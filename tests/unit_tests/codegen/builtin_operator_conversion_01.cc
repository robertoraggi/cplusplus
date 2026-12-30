// RUN: %cxx -std=c++26 -toolchain wasm32 -emit-llvm %s -o - | %filecheck %s

struct S {
  int member;
};
struct Pointer {
  operator S*();
};
struct Member {
  operator int S::*();
};
struct Reference {
  operator int&();
};
struct Number {
  operator int();
  operator const char*();
};

int access(Pointer p, Member m) { return p->*m; }
int postfix(Reference r) { return r++; }
int select(Number n) { return n + 1; }

// CHECK-LABEL: define {{.*}} @_Z6select6Number(
// CHECK-NOT: @_ZN6NumbercvPKcEv(
// CHECK: call {{.*}} @_ZN6NumbercviEv(
// CHECK-NOT: @_ZN6NumbercvPKcEv(
// CHECK: ret i32

// CHECK-LABEL: define {{.*}} @_Z7postfix9Reference(
// CHECK: %[[OBJECT:.*]] = call {{.*}} @_ZN9ReferencecvRiEv(
// CHECK: %[[OLD:.*]] = load i32, ptr %[[OBJECT]]
// CHECK: %[[NEW:.*]] = add {{.*}}i32 %[[OLD]], 1
// CHECK: store i32 %[[NEW]], ptr %[[OBJECT]]

// CHECK-LABEL: define {{.*}} @_Z6access7Pointer6Member(
// CHECK: call {{.*}} @_ZN7PointercvP1SEv(
// CHECK: call {{.*}} @_ZN6MembercvM1SiEv(
