// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

namespace N {
struct X {};
int f(X);
}

auto f(int);
int adl = f(N::X{});

auto later();
auto later() { return 1; }
int (*pointer)() = later;
auto address = &later;
decltype(later) *alias = later;

auto recursive(int n) {
  if (n == 0) return 0;
  auto self = &recursive;
  return self(n - 1);
}

template <class T>
auto identity(T t) {
  return t;
}
int (*deduced)(int) = identity;
auto specialization = &identity<long>;
