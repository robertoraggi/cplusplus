// RUN: %cxx -verify -fsyntax-only %s

constexpr int g = 5;

struct T {
  static constexpr int f(int a = g, int g = 2) { return a + g; }
};

static_assert(T::f() == 7);

struct U {
  int f(int a = m, int m = 2);  // expected-error {{use of undeclared identifier 'm'}}
};
