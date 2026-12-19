// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct B {
  int y;
  int f();
  template <class T>
  int g();
  template <class T>
  struct C {};
  template <class T>
  using AL = C<T>;
  ~B();
};

namespace N {
template <class T>
struct C {};
template <class T>
void tf();
void nf();
int v;
template <class T>
using AL = C<T>;
}  // namespace N

template <template <class> class TT>
struct X {};

void use(B b, B* pb) {
  // expected-error@+1 {{expected a template argument list}}
  b.template y;
  // expected-error@+1 {{expected a template argument list}}
  pb->template y;
  // expected-error@+1 {{expected a template argument list}}
  b.template f();
  // expected-error@+1 {{expected a template argument list}}
  N::template nf();
  // expected-error@+1 {{expected a template argument list}}
  N::template v;
  // expected-error@+1 {{'template' cannot precede '~'}}
  b.template ~B();
  b.template g<int>();
  pb->template g<int>();
  b.B::template g<int>();
  N::template tf<int>();
  X<N::template C> x1;
  X<N::template AL> x2;
  N::template C<int> c1;
  B::template C<int> c2;
  X<B::template C> x3;
  X<B::template AL> x4;
}
