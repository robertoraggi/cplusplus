// RUN: %cxx --target=aarch64-linux-gnu -fexceptions -emit-llvm %s -o %t.aarch64.ll
// RUN: %filecheck %s < %t.aarch64.ll
// RUN: %filecheck %s --check-prefix=MODULE < %t.aarch64.ll
// RUN: %cxx --target=x86_64-linux-gnu -fexceptions -emit-llvm %s -o %t.x86_64.ll
// RUN: %filecheck %s < %t.x86_64.ll
// RUN: %filecheck %s --check-prefix=MODULE < %t.x86_64.ll
// RUN: %cxx --target=arm64-apple-macosx -fexceptions -emit-llvm %s -o %t.macos.ll
// RUN: %filecheck %s < %t.macos.ll
// RUN: %filecheck %s --check-prefix=MODULE < %t.macos.ll

void quiet() noexcept;
void loud();

int catchesNothing() {
  try {
    quiet();
  } catch (int) {
    loud();
    return 1;
  }
  return 0;
}

struct Base {
  virtual ~Base();
};

struct Derived : Base {
  ~Derived() override;
};

Derived::~Derived() {}

void terminatesNever() noexcept { quiet(); }

// CHECK-DAG: define {{.*}}i32 @_Z14catchesNothingv(){{( #[0-9]+)?}} {
// CHECK-DAG: define {{.*}}void @_ZN7DerivedD0Ev(ptr %{{[0-9]+}}){{( #[0-9]+)?}} {
// CHECK-DAG: define {{.*}}void @_Z15terminatesNeverv(){{( #[0-9]+)?}} {

// MODULE-NOT: = landingpad
// MODULE-NOT: @__cxa_begin_catch
// MODULE-NOT: @_ZSt9terminatev
// MODULE-NOT: @_Z4loudv
