// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Object {
  int member;
};

template <class T>
auto parenthesized() {
  return (T::member);
  // expected-error@-1 {{invalid use of non-static data member 'member'}}
}

template <class T>
auto missing() {
  return -T::absent;
  // expected-error@-1 {{no member named 'absent' in 'Object'}}
}

auto first = parenthesized<Object>();
// expected-note@-1 {{in instantiation of function template specialization 'parenthesized<Object>' requested here}}

auto second = missing<Object>();
// expected-note@-1 {{in instantiation of function template specialization 'missing<Object>' requested here}}
