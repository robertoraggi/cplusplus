// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void f(int);
void f(double);

struct A {
  static void h(int);
  static void h(double);
};

template <class T>
void nondependent() {
  f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
}

template <class T>
void dependent() {
  T::h;
  // expected-error@-1 {{overload set 'h' does not select exactly one function}}
}

template void dependent<A>();
// expected-note@-1 {{in instantiation of function template specialization 'dependent<A>' requested here}}

template <class T>
void target() {
  void (*p)(int) = T::h;
}

template void target<A>();

auto lambda = [](auto) {
  f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
};

struct Base {
  void m(int);
  void m(double);
};

struct Derived : Base {
  using Base::m;
  void k() {
    m;
    // expected-error@-1 {{overload set 'm' does not select exactly one function}}
    this->m;
    // expected-error@-1 {{overload set 'm' does not select exactly one function}}
    &Base::m;
    // expected-error@-1 {{overload set 'm' does not select exactly one function}}
  }
};
