// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct A {
  // expected-error@+1 {{'this' outside an implicit object member function}}
  void f(decltype(this) p);
  auto g() const -> decltype(this);
};
