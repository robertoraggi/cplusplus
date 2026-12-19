// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct K {
  K(int);
  K(double);
};

auto q() -> int*;

void g() {
  // expected-error@+1 {{left operand to ? is 'int*', but right operand is of type 'double'}}
  K a(true ? q() : 1.5);
  // expected-error@+1 {{left operand to ? is 'int*', but right operand is of type 'double'}}
  K b{true ? q() : 1.5};
  // expected-error@+1 {{left operand to ? is 'int*', but right operand is of type 'double'}}
  new K(true ? q() : 1.5);
}

struct M {
  K k;
  // expected-error@+1 {{left operand to ? is 'int*', but right operand is of type 'double'}}
  M() : k(true ? q() : 1.5) {}
};
