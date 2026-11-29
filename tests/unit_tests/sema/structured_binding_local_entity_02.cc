// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Pair {
  int first;
  int second;
};

void captureStaticBinding() {
  static auto [first, second] = Pair{1, 2};
  auto lambda = [first] { return first; };
  // expected-error@-1 {{'first' cannot be captured because it does not have automatic storage duration}}
}

void nameAutomaticBinding() {
  auto [first, second] = Pair{1, 2};
  auto lambda = [] { return first; };
  // expected-error@-1 {{variable 'first' cannot be implicitly captured in a lambda with no capture-default specified}}
}
