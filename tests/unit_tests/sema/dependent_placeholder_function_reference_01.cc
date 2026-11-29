// RUN: %cxx -std=c++23 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class F>
struct Entry {
  F function;
};

template <class T>
struct Visitor {
  static constexpr decltype(auto) invoke(T value) {
    if constexpr (sizeof(T) == sizeof(int))
      return +value;
    else
      return value;
  }

  static constexpr auto table() { return Entry<T (*)(T)>{&invoke}; }
};

static_assert(Visitor<int>::table().function(42) == 42);
static_assert(Visitor<double>::table().function(2.5) == 2.5);
