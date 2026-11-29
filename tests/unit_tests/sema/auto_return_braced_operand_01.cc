// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto list() { return {1, 2}; }
// expected-error@-1 {{cannot deduce 'auto' from a return statement with a braced-init-list operand}}

int use = list();
