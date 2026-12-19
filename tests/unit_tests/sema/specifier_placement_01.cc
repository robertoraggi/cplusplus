// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

// expected-error@+1 {{'friend' cannot appear in this declaration}}
friend void f1();
// expected-error@+1 {{'mutable' cannot appear in this declaration}}
mutable int m1;

struct S {
  mutable int ok;
  friend void f2();
  // expected-error@+1 {{'mutable' cannot appear in this declaration}}
  static mutable int m2;
  // expected-error@+1 {{'mutable' cannot appear in this declaration}}
  mutable const int m3 = 0;
  // expected-error@+1 {{'mutable' cannot appear in this declaration}}
  mutable void m4();
  // expected-error@+1 {{'extern' cannot appear in this declaration}}
  extern int e1;
};

void body() {
  // expected-error@+1 {{'inline' cannot appear in this declaration}}
  inline int i1 = 0;
  // expected-error@+1 {{'friend' cannot appear in this declaration}}
  friend void f3();
  // expected-error@+1 {{'static' cannot appear in this declaration}}
  static void s1();
  extern int e2;
  static int s2;
}
