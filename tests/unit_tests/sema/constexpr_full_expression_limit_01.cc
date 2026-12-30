// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

constexpr int count(int limit) {
  int i = 0;
  while (i < limit) {
    {
      { ++i; }
    }
  }
  return i;
}

static_assert(count(520'000) == 520'000);

static_assert(count(2'000'000) == 2'000'000);
// expected-error@-1 {{static assertion expression is not an integral constant expression}}
