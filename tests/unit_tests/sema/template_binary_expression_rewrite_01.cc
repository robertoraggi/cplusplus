// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

namespace numbers {
struct Number {
  int value;
};

constexpr Number operator+(Number a, Number b) { return {a.value + b.value}; }
constexpr Number operator-(Number a, Number b) { return {a.value - b.value}; }
constexpr Number operator*(Number a, Number b) { return {a.value * b.value}; }
}

template <class T>
constexpr T evaluate(T a, T b, T c, T d) {
  return a - b - c + d * a + b * c;
}

static_assert(evaluate(8, 2, 3, 4) == 41);
static_assert(evaluate(numbers::Number{8}, numbers::Number{2}, numbers::Number{3},
                       numbers::Number{4})
                  .value == 41);

template <class T>
constexpr bool safe_divide(T n, T d) {
  return d != 0 && n / d > 1 || n == 1;
}

static_assert(safe_divide(8, 4));
static_assert(safe_divide(1, 0));
static_assert(!safe_divide(2, 0));
