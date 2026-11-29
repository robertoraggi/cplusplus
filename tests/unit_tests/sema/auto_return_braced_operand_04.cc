// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto discarded() {
  if constexpr (false) return {2};
  return 1;
}

static_assert(__is_same(decltype(discarded()), int));

// expected-no-diagnostics
