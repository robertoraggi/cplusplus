// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto value = undeclared;
// expected-error@-1 {{use of undeclared identifier 'undeclared'}}

int use = value;
