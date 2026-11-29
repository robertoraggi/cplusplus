// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto declared();
void take(void (*)());

auto copy = declared;
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
auto address = &declared;
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
void (&reference)() = declared;
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}

void pass() {
  take(declared);
  // expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
}
