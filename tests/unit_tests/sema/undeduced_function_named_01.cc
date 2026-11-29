// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto declared();

int use() {
  declared;
  // expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
  (void)declared;
  // expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
  return (declared, 1);
  // expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
}
