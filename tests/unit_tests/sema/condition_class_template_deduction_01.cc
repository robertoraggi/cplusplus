// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// RUN: %cxx -std=c++17 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct Optional {
  T value;

  constexpr Optional(T value) : value(value) {}
  constexpr explicit operator bool() const { return true; }
  constexpr const T& operator*() const { return value; }
};

constexpr int direct() {
  if (Optional result{42}) return *result;
  return 0;
}

template <class T>
constexpr T nested(T value) {
  if (Optional outer = Optional<T>(value)) {
    if (Optional inner = Optional<T>(*outer)) return *inner;
  }
  return {};
}

static_assert(direct() == 42);
static_assert(nested(42) == 42);
