// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Object {
  auto declared();
};

int use(Object object) {
  return object.declared();
  // expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
}
