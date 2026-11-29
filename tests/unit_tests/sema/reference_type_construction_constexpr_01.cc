// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct Base {
  int value;
};

struct Derived : Base {};

using Reference = int&;
using RvalueReference = int&&;
using ConstReference = const int&;
using BaseReference = Base&;

constexpr auto assignThroughBraced() -> int {
  int x = 1;
  Reference{x} = 5;
  return x;
}

static_assert(assignThroughBraced() == 5);

constexpr auto assignThroughParenthesized() -> int {
  int x = 1;
  (Reference(x)) = 6;
  return x;
}

static_assert(assignThroughParenthesized() == 6);

constexpr auto bindBase() -> int {
  Derived derived{{7}};
  BaseReference{derived}.value = 8;
  return BaseReference{derived}.value;
}

static_assert(bindBase() == 8);

constexpr auto bindTemporaries() -> int {
  return ConstReference{4} + RvalueReference{5};
}

static_assert(bindTemporaries() == 9);
