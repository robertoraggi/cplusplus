// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct A {
  void d();
  void e() = delete;
  template <class T>
  void t(T);
};

// expected-error@+1 {{deleted definition of 'd' is not the first declaration of the function}}
void A::d() = delete;

void f();
// expected-error@+1 {{deleted definition of 'f' is not the first declaration of the function}}
void f() = delete;
void g() = delete;

template <class T>
void h(T);
template <>
void h(int) = delete;
template <>
void A::t(int) = delete;
