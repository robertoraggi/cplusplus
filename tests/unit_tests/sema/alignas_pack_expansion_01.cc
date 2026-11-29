// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct alignas(T) One {
  char c;
};
static_assert(alignof(One<double>) == alignof(double));

template <class... T>
struct alignas(T...) Types {
  char c;
};
static_assert(alignof(Types<char, double, int>) == alignof(double));
static_assert(alignof(Types<>) == 1);

template <int... N>
struct alignas(N...) Values {
  char c;
};
static_assert(alignof(Values<2, 16, 4>) == 16);

template <class... T>
struct Member {
  alignas(T...) char c;
};
static_assert(alignof(Member<char, double>) == alignof(double));
