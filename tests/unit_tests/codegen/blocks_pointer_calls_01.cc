// RUN: %cxx --target=arm64-apple-macosx -std=c++17 -emit-llvm -S %s -o %t.cxx.ll
// RUN: %filecheck %s --check-prefix=NOEXCEPT < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=THROWING < %t.cxx.ll
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -fblocks -std=c++17 -S -emit-llvm %s -o %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=NOEXCEPT < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=THROWING < %t.clang.ll %}

struct Guard {
  ~Guard();
};

void callNoexcept(void (^b)() noexcept) {
  Guard g;
  b();
}

// NOEXCEPT-LABEL: define void @_Z12callNoexceptU13block_pointerDoFvvE(
// NOEXCEPT: invoke void %{{[0-9]+}}(ptr
// NOEXCEPT: landingpad
// NOEXCEPT: {{^}}}

void callThrowing(void (^b)()) {
  Guard g;
  b();
}

// THROWING-LABEL: define void @_Z12callThrowingU13block_pointerFvvE(
// THROWING: invoke void %{{[0-9]+}}(ptr
// THROWING: landingpad
// THROWING: {{^}}}
