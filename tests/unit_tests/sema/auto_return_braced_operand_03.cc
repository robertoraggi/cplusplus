// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

decltype(auto) list() { return {2}; }
// expected-error@-1 {{cannot deduce 'decltype(auto)' from a return statement with a braced-init-list operand}}
