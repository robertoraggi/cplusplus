// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct Pair {
  int first;
  int second;
};

auto staticBindings() -> int {
  static auto [first, second] = Pair{1, 2};
  return [] { return first + second; }();
}

auto threadLocalBindings() -> int {
  thread_local auto [first, second] = Pair{3, 4};
  return [] { return first; }();
}

auto staticArrayBindings() -> int {
  int array[2] = {5, 6};
  static auto [first, second] = array;
  return [] { return first + second; }();
}
