// RUN: %cxx -verify -fsyntax-only %s
// expected-no-diagnostics

static_assert(__has_attribute(using_if_exists));
static_assert(__has_attribute(__using_if_exists__));
static_assert(__has_cpp_attribute(clang::using_if_exists) > 0);
static_assert(__has_cpp_attribute(_Clang::using_if_exists) > 0);

namespace a {
void exists();
struct S {
  int x;
};
}  // namespace a

namespace b {
using a::exists __attribute__((__using_if_exists__));
using a::missing __attribute__((__using_if_exists__));
using a::missing __attribute__((__using_if_exists__));
using a::missing2 [[clang::using_if_exists]];
[[clang::using_if_exists]] using a::missing3;
using a::S __attribute__((using_if_exists)),
    a::missing4 __attribute__((using_if_exists));
[[clang::using_if_exists]] using a::missing5, a::missing6;
using ::nonexistent_global __attribute__((__using_if_exists__));
}  // namespace b

namespace c {
using b::missing;
using b::missing2 __attribute__((using_if_exists));
using b::nonexistent_global;
}  // namespace c

struct Base {
  int x;
};

struct Derived : Base {
  using Base::x __attribute__((using_if_exists));
  using Base::nope __attribute__((using_if_exists));
  [[clang::using_if_exists]] using Base::nope2;
};

template <class T>
struct TDerived : T {
  using T::x __attribute__((using_if_exists));
  using T::nope __attribute__((using_if_exists));
  [[clang::using_if_exists]] using T::nope2;
};

template <class... Ts>
struct Pack : Ts... {
  using Ts::missing... __attribute__((using_if_exists));
};

struct Empty1 {};
struct Empty2 {};

TDerived<Base> td;
Pack<Empty1, Empty2> pack;

int use_existing() {
  using a::missing __attribute__((using_if_exists));
  b::exists();
  b::S s{1};
  return s.x + td.x;
}

template <class T>
constexpr auto probe(int) -> decltype(T::nope, int{}) {
  return 1;
}

template <class T>
constexpr int probe(...) {
  return 0;
}

static_assert(probe<Derived>(0) == 0);
static_assert(probe<TDerived<Base>>(0) == 0);
