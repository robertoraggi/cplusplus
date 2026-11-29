// RUN: %cxx -std=c++26 -fsyntax-only %s

#include <compare>
#include <type_traits>

struct Member {
  double t;
  auto operator<=>(const Member&) const;
};

auto Member::operator<=>(const Member&) const = default;

static_assert(
    std::is_same_v<decltype(Member{} <=> Member{}), std::partial_ordering>);

struct Friend {
  int v;
  friend constexpr bool operator==(const Friend&, const Friend&);
};

constexpr bool operator==(const Friend&, const Friend&) = default;

static_assert(Friend{1} == Friend{1});
static_assert(!(Friend{1} == Friend{2}));

struct Equality {
  int v;
  constexpr bool operator==(const Equality&) const;
};

constexpr bool Equality::operator==(const Equality&) const = default;

static_assert(Equality{1} == Equality{1});
static_assert(Equality{1} != Equality{2});
static_assert(!noexcept(Equality{} == Equality{}));

template <class T>
struct Templated {
  T t;
  auto operator<=>(const Templated&) const;
};

template <class T>
auto Templated<T>::operator<=>(const Templated&) const = default;

static_assert(std::is_same_v<decltype(Templated<double>{} <=>
                                      Templated<double>{}),
                             std::partial_ordering>);
