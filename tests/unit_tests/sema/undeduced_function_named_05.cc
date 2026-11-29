// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
auto declared(T);

auto address = &declared<int>;
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}

template <class T>
struct S {
  auto member();
};

auto member = &S<int>::member;
// expected-error@-1 {{cannot name 'member' while its placeholder type is undeduced}}
