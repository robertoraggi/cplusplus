// RUN: %cxx -fsyntax-only -ast-dump %s | %filecheck %s

constexpr bool disabled() { return false; }
constexpr int selector() { return 3; }

void f() {
  if (disabled()) {}
  while (disabled()) {}
  for (; disabled();) {}
  do {} while (disabled());
  switch (selector()) {
    case 3:
      break;
  }
}

// CHECK: if-statement
// CHECK: condition: const-expression [prvalue bool]
// CHECK: expression: call-expression [prvalue bool]
// CHECK: while-statement
// CHECK: condition: const-expression [prvalue bool]
// CHECK: for-statement
// CHECK: condition: const-expression [prvalue bool]
// CHECK: do-statement
// CHECK: expression: const-expression [prvalue bool]
// CHECK: switch-statement
// CHECK: condition: const-expression [prvalue int]
