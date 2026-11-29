// RUN: %cxx -verify -fsyntax-only -std=c++26 %s

template <class T, class U>
constexpr bool is_same = false;

template <class T>
constexpr bool is_same<T, T> = true;

static_assert(is_same<decltype(1.0i), _Complex double>);
static_assert(is_same<decltype(1.0iF), _Complex float>);
static_assert(is_same<decltype(1.0j), _Complex double>);
static_assert(is_same<decltype(2i), _Complex int>);
static_assert(is_same<decltype(2ui), _Complex unsigned>);
static_assert(__real__ 2.5i == 0 && __imag__ 2.5i == 2.5);
static_assert(__imag__ 3i == 3);

constexpr _Complex double z = 1.0 + 2.0i;
static_assert(__real__ z == 1.0 && __imag__ z == 2.0);

namespace cooked {
constexpr int operator""i(long double) { return 1; }
static_assert(is_same<decltype(2.0i), int>);
static_assert(2.0i == 1);
static_assert(is_same<decltype(2i), _Complex int>);
static_assert(is_same<decltype(2.0iF), _Complex float>);
}  // namespace cooked

namespace raw {
constexpr int operator""i(const char*) { return 7; }
static_assert(2i == 7);
static_assert(2.5i == 7);
}  // namespace raw

namespace numeric_template {
template <char...>
constexpr int operator""il() {
  return 9;
}
static_assert(2il == 9);
static_assert(is_same<decltype(2.0if), _Complex float>);
}  // namespace numeric_template

// expected-error@+1 {{no matching literal operator for '_x'}}
auto missing = 2_x;
