// RUN: %cxx -std=c++26 -fsyntax-only %s

#include <compare>

struct Plain {
  int a : 3;
  int : 0;
  int b;
  constexpr auto operator<=>(const Plain&) const = default;
};

static_assert(Plain{1, 2} < Plain{1, 3});
static_assert(Plain{1, 2} == Plain{1, 2});

template <class T>
struct Templated {
  T a : 3;
  T : 2;
  T b;
  constexpr auto operator<=>(const Templated&) const = default;
};

static_assert(Templated<int>{1, 2} < Templated<int>{1, 3});
static_assert(Templated<int>{1, 2} == Templated<int>{1, 2});
static_assert(Templated<int>{1, 2} != Templated<int>{1, 3});
