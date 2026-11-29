// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
constexpr int read() {
  constexpr T width = 2;
  return []() -> int {
    struct Bits {
      unsigned int value : width;
    };
    enum Value { two = width };
    alignas(width) char aligned = Bits{two}.value;
    switch (aligned) {
      case width:
        return width;
      default:
        return 0;
    }
  }();
}

static_assert(read<int>() == 2);
static_assert(read<unsigned>() == 2);
