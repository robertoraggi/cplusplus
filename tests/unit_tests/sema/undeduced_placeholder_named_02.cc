// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class>
concept Any = true;

template <class T>
Any auto declared(T);

int use() {
  return declared(1);
  // expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
}
