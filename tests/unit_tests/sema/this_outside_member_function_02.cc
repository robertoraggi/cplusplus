// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct A {
  // expected-error@+1 {{'this' outside an implicit object member function}}
  decltype(this) p;
  // expected-error@+1 {{'this' outside an implicit object member function}}
  using T = decltype(this);
  // expected-error@+1 {{'this' outside an implicit object member function}}
  static const int s = sizeof(this);
  // expected-error@+1 {{'this' outside an implicit object member function}}
  template <int N = sizeof(this)>
  void t();
  // expected-error@+1 {{'this' outside an implicit object member function}}
  enum { E = sizeof(this) };
  // expected-error@+1 {{'this' outside an implicit object member function}}
  void xo(this A& self) { (void)this; }
  // expected-error@+1 {{'this' outside an implicit object member function}}
  friend void fr() { (void)this; }
};

// expected-error@+1 {{'this' outside an implicit object member function}}
int g = sizeof(this);
