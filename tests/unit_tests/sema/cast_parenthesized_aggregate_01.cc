// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// RUN: %cxx -std=c++17 -verify -fsyntax-only %s
// expected-no-diagnostics

struct Point {
  int x;
  double y = 2.5;
  int z;
};

struct Base {
  int value;
};

struct Derived : Base {
  int extra;
};

constexpr Point cast = (Point)1;
static_assert(cast.x == 1 && cast.y == 2.5 && cast.z == 0);

constexpr Point named = static_cast<Point>(7);
static_assert(named.x == 7 && named.z == 0);

constexpr Point functional = Point(3);
static_assert(functional.x == 3);

constexpr Derived derived = static_cast<Derived>(Base{4});
static_assert(derived.value == 4 && derived.extra == 0);

static_assert(__is_same(decltype((Point)1), Point));
