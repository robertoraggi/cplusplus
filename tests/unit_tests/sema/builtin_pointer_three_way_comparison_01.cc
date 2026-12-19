// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

#include <compare>

template <class T>
struct Ref {
  T* pointer;

  constexpr operator T*() const { return pointer; }
};

template <class L, class R>
concept ThreeWayComparable = requires(const L& left, const R& right) {
  left <=> right;
};

template <class L, class R>
constexpr auto compare(const L& left, const R& right) {
  return left <=> right;
}

using Function = int();
static_assert(!ThreeWayComparable<Function*, Function*>);
static_assert(!ThreeWayComparable<Ref<Function>, Ref<Function>>);
static_assert(ThreeWayComparable<void*, Ref<const void>>);

int objects[2];
static_assert(compare(Ref<int>{objects}, Ref<const int>{objects + 1}) ==
              std::strong_ordering::less);
