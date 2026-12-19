// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Q {
  static void f();
  template <class T>
  struct C {};
  template <class T>
  static int g();
};

template <template <class> class TT>
struct X {};

template <class T>
void k() {
  // expected-error@+1 {{expected a template argument list}}
  T::template f;
}

template <class T>
void ok() {
  X<T::template C> x;
  typename T::template C<int> c;
  (void)T::template g<int>();
}

void z() {
  // expected-note@+1 {{in instantiation of function template specialization 'k<Q>' requested here}}
  k<Q>();
  ok<Q>();
}
