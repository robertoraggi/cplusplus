// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto& reference() {}
// expected-error@-1 {{cannot deduce 'auto&' from a return statement with no operand}}
