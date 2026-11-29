// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void readsReference() {
  constexpr int value = 2;
  constexpr const int& reference = value;
  auto use = [] {
    // expected-error@+1 {{variable 'reference' cannot be implicitly captured in a lambda with no capture-default specified}}
    return &reference;
  };
  (void)use;
}
