// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

constexpr int fixed = 11;

struct View {
  const int& value;
};

constexpr bool hasSameAddress() {
  constexpr View view{fixed};
  return [] { return &view.value; }() == &fixed;
}

static_assert(hasSameAddress());
