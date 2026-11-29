// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,ARM64
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,X86

struct M {
  M();
  M(const M&);
  M(M&&);
};

void tryBlock() {
  M m;
  try {
    throw m;
  } catch (...) {
  }
}

// CHECK-LABEL: define {{.*}}void @_Z8tryBlockv(
// ARM64: {{call|invoke}} ptr @_ZN1MC1ERKS_(
// X86: {{call|invoke}} void @_ZN1MC1ERKS_(
// CHECK: {{call|invoke}} void @__cxa_throw(
