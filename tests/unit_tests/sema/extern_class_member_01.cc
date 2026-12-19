// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct A {
  void f();
  static void g();
  static int s;
  // expected-error@+1 {{'extern' cannot appear in this declaration}}
  extern int m;
  // expected-error@+1 {{'extern' cannot appear in this declaration}}
  extern void h();
};

// expected-error@+1 {{'extern' cannot appear in this declaration}}
extern void A::f() {}
// expected-error@+1 {{'extern' cannot appear in this declaration}}
extern void A::g() {}
// expected-error@+1 {{'extern' cannot appear in this declaration}}
extern int A::s = 1;
// expected-error@+1 {{'extern' cannot appear in this declaration}}
void p(extern int);

void q() {
  extern int k;
  extern void r();
}
