// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
auto* pointer(T) {}
// expected-error@-1 {{cannot deduce 'auto*' from a return statement with no operand}}

int use = (pointer(1), 0);
// expected-note@-1 {{in instantiation of function template specialization 'pointer<int>' requested here}}
