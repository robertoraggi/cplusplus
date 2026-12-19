// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct A {
  void f();
  static void g();
  static int s;
  static int r;
  static constexpr int n = 5;
  template <class T>
  void t(T);
  template <class T>
  static constexpr int v = 7;
  struct B {
    void h();
  };
};

// expected-error@+1 {{redeclaration of class member 'f' outside its class definition is not a definition}}
void A::f();
// expected-error@+1 {{redeclaration of class member 'g' outside its class definition is not a definition}}
void A::g();
// expected-error@+1 {{redeclaration of class member 'h' outside its class definition is not a definition}}
void A::B::h();
template <class T>
// expected-error@+1 {{redeclaration of class member 't' outside its class definition is not a definition}}
void A::t(T);
// expected-error@+1 {{redeclaration of class member 's' outside its class definition is not a definition}}
extern "C++" int A::s;
extern "C++" int A::r = 1;
constexpr int A::n;
template <class T>
constexpr int A::v;
template <>
void A::t(int);
template void A::t(long);
template <class T>
void A::t(T) {}

struct F {
  friend void A::f();
};

template <class T>
struct K {
  void f();
  static int s;
};

template <class T>
// expected-error@+1 {{redeclaration of class member 'f' outside its class definition is not a definition}}
void K<T>::f();
template <>
void K<int>::f();
template <>
int K<int>::s;
template <class T>
void K<T>::f() {}
template <class T>
int K<T>::s;
template void K<long>::f();
