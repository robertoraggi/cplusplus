// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto declared();

int use() {
  return declared();
  // expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
}
