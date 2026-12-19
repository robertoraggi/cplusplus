// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct S {
  int x = sizeof(*this);
  void f();
  static void g() {
    // expected-error@+1 {{'this' outside an implicit object member function}}
    (void)this;
  }
  auto h() -> decltype(this);
};

void S::f() { (void)this; }

void free_function() {
  // expected-error@+1 {{'this' outside an implicit object member function}}
  (void)this;
}
