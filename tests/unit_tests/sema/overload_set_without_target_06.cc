// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
int distinct(T);
template <class T>
int distinct(T*);
static_assert(__is_same(decltype(distinct<int>), int(int*)));
static_assert(__is_same(decltype(&distinct<int>), int (*)(int*)));
decltype(auto) distinctReference = (distinct<int>);
static_assert(__is_same(decltype(distinctReference), int (&)(int*)));

template <class T>
concept Sized = sizeof(T) > 0;
template <class T>
int ordered(T) requires Sized<T>;
template <class T>
int ordered(T) requires (Sized<T> && sizeof(T) >= sizeof(int));
static_assert(__is_same(decltype((ordered<int>)), int (&)(int)));

template <bool B>
struct X {
  void e(int) requires B;
  void e(int);
  void f(short) requires B;
  void f(long);
  template <typename>
  void g(short) requires B;
  template <typename>
  void g(long);
};

namespace A {
void h(int);
}
namespace B {
void h(int);
}
using A::h;
using B::h;

template <class T>
void unrelated();
template <class T>
void unrelated(int);

void selections() {
  &X<true>::e;
  &X<true>::f;
  // expected-error@-1 {{overload set 'f' does not select exactly one function}}
  &X<true>::g<int>;
  // expected-error@-1 {{overload set 'g' does not select exactly one function}}
  h;
  // expected-error@-1 {{overload set 'h' does not select exactly one function}}
  &unrelated<int>;
  // expected-error@-1 {{overload set 'unrelated' does not select exactly one function}}
}
