// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct M {
  M() = default;
  M(const M&) = delete;
  M(M&&) = default;
};

struct P {
  M a;
  M b;
};

M returned() {
  auto [a, b] = P{};
  return a; // expected-error {{use of deleted function 'M'}}
}

void thrown() {
  auto [a, b] = P{};
  throw b; // expected-error {{use of deleted function 'M'}}
}
