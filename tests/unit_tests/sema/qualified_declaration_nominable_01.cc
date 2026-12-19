// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

namespace Q {
namespace V {
void f();
}
void V::f() {}
// expected-error@+1 {{qualified name 'g' does not correspond to any declaration nominable in 'Q::V'}}
void V::g() {}
namespace V {
void g();
}
}  // namespace Q

struct A {
  static int s;
  int m;
  struct B;
};

// expected-error@+1 {{qualified name 'zz' does not correspond to any declaration nominable in 'A'}}
int A::zz;
// expected-error@+1 {{a non-static data member cannot be redeclared outside its class definition}}
int A::m;
struct A::B {};
// expected-error@+1 {{qualified name 'C' does not correspond to any declaration nominable in 'A'}}
struct A::C {};

namespace N {
extern int v;
inline namespace I {
void f();
extern int w;
struct C;
}  // namespace I
}  // namespace N

// expected-error@+1 {{qualified name 'x' does not correspond to any declaration nominable in 'N'}}
int N::x;
int N::v = 1;
void N::f() {}
int N::w = 2;
struct N::C {
  int x;
};
// expected-error@+1 {{qualified name 'D' does not correspond to any declaration nominable in 'N'}}
struct N::D {};

template <class T>
struct K {
  static int s;
  void f();
};

template <class T>
// expected-error@+1 {{qualified name 't' does not correspond to any declaration nominable in 'K<T>'}}
int K<T>::t;
template <class T>
int K<T>::s;
template <class T>
// expected-error@+1 {{qualified name 'g' does not correspond to any declaration nominable in 'K<T>'}}
void K<T>::g() {}
