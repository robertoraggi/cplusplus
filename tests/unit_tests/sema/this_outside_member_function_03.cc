// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct A {
  int a;
  // expected-error@+1 {{'this' outside an implicit object member function}}
  void f1(int x = sizeof(this));
  // expected-error@+1 {{'this' outside an implicit object member function}}
  void f2(A* p = this);
  // expected-error@+1 {{invalid use of non-static data member 'a'}}
  void f3(int x = a);
  void f4(int x = sizeof(a));
  void f5(int x = [] {
    struct L {
      int g() { return sizeof(*this); }
    };
    return 0;
  }());
  void f6();
};

void A::f6() {
  // expected-error@+1 {{'this' outside an implicit object member function}}
  void g(int x = sizeof(this));
  // expected-error@+1 {{'this' outside an implicit object member function}}
  auto l = [this](int x = sizeof(this)) { return x; };
  struct L {
    // expected-error@+1 {{'this' outside an implicit object member function}}
    void h(int x = sizeof(this));
  };
}
