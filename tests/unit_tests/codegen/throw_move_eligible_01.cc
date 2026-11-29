// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,ARM64
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,X86

struct M {
  M();
  M(const M&);
  M(M&&);
};

void local() {
  M m;
  throw m;
}

// CHECK-LABEL: define {{.*}}void @_Z5localv(
// ARM64: {{call|invoke}} ptr @_ZN1MC1EOS_(
// X86: {{call|invoke}} void @_ZN1MC1EOS_(
// CHECK: {{call|invoke}} void @__cxa_throw(
