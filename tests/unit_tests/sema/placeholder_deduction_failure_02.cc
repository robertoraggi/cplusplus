// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto uninitialized;
// expected-error@-1 {{variable with 'auto' type must be initialized}}

int use = uninitialized;
