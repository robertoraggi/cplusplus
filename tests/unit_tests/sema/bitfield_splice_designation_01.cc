// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <meta>

struct S {
  int a : 3;
  int b : 5;
};

void f(S& s) {
  int& r1 = s.[:^^S::b:];    // expected-error {{invalid initialization of reference of type 'int&' from expression of type 'int'}}
  int& r2 = (s.[:^^S::b:]);  // expected-error {{invalid initialization of reference of type 'int&' from expression of type 'int'}}
  auto p = &s.[:^^S::b:];    // expected-error {{cannot take the address of a bit-field}}
  const int& r3 = s.[:^^S::b:];
}
