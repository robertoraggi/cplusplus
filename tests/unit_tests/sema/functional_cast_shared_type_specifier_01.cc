// RUN: %cxx -std=c++23 -verify -fsyntax-only %s
// expected-no-diagnostics

namespace Example {
template <class T> struct Box {
  T value;
};
using Scalar = int;
constexpr int number = 4;
constexpr int call(int value) { return value + 1; }
}

static_assert(Example::Box<int>{3}.value == 3);
static_assert(Example::Box<int>(3).value == 3);
static_assert(Example::Box{3}.value == 3);
static_assert(Example::Box(3).value == 3);
static_assert(Example::Scalar{3} == 3);
static_assert(Example::Scalar(3) == 3);
static_assert(Example::call((Example::number)) == 5);
static_assert((Example::Scalar)Example::number == 4);
static_assert(sizeof(Example::number) == sizeof(int));

template <class... Ts> constexpr int sum(Ts... values) {
  return (Example::Scalar(values) + ... + Example::number);
}
static_assert(sum(1, 2) == 7);

int main() { return Example::Box(Example::call(6)).value != 7; }
