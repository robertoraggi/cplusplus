// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto afterDeduction(bool flag) {
  if (flag) return 1;
  return {2};
  // expected-error@-1 {{cannot deduce 'auto' from a return statement with a braced-init-list operand}}
}
