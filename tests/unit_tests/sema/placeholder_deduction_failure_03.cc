// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto failed() { return undeclared; }
// expected-error@-1 {{use of undeclared identifier 'undeclared'}}

int first = failed();
int second = failed();
