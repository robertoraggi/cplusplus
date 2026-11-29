// RUN: %cxx -std=c++26 -fsyntax-only %s

#include <compare>
#include <type_traits>
#include <utility>

template <class T>
concept EqComparable = requires(const T& t) { t == t; };

template <class T>
concept NotEqComparable = requires(const T& t) { t != t; };

template <class T>
concept ThreeWayComparable = requires(const T& t) { t <=> t; };

namespace deletion {

template <class T>
struct Reference {
  T& r;
  bool operator==(const Reference&) const = default;
};

static_assert(!EqComparable<Reference<int>>);
static_assert(!NotEqComparable<Reference<int>>);

template <class T>
struct FriendReference {
  T& r;
  friend bool operator==(const FriendReference&,
                         const FriendReference&) = default;
};

static_assert(!EqComparable<FriendReference<int>>);

template <class T>
struct Variant {
  union {
    T a;
    int b;
  };
  bool operator==(const Variant&) const = default;
};

static_assert(!EqComparable<Variant<int>>);

struct Ambiguous {
  bool operator==(const Ambiguous&) const;
  bool operator==(Ambiguous) const;
};

template <class T>
struct Member {
  T m;
  bool operator==(const Member&) const = default;
};

static_assert(!EqComparable<Member<Ambiguous>>);
static_assert(EqComparable<Member<int>>);

struct EqualityOnly {
  bool operator==(const EqualityOnly&) const = default;
};

template <class T>
struct Ordered {
  T t;
  std::strong_ordering operator<=>(const Ordered&) const = default;
};

static_assert(!ThreeWayComparable<Ordered<EqualityOnly>>);

template <class T>
struct Outer {
  struct Inner {
    T& r;
    bool operator==(const Inner&) const = default;
  };
};

static_assert(!EqComparable<Outer<int>::Inner>);

template <class T>
constexpr int pick(const T& t)
  requires requires { t == t; }
{
  return 1;
}

template <class T>
constexpr int pick(const T&) {
  return 2;
}

int i;
static_assert(pick(Reference<int>{i}) == 2);
static_assert(pick(Member<int>{1}) == 1);

}  // namespace deletion

namespace exception_specification {

struct Throwing {
  int v;
  bool operator==(const Throwing&) const noexcept(false) { return true; }
};

template <class T>
struct Equality {
  T t;
  bool operator==(const Equality&) const = default;
  bool operator!=(const Equality&) const = default;
};

static_assert(!noexcept(Equality<Throwing>{} == Equality<Throwing>{}));
static_assert(noexcept(Equality<int>{} == Equality<int>{}));
static_assert(!noexcept(Equality<Throwing>{} != Equality<Throwing>{}));
static_assert(noexcept(Equality<int>{} != Equality<int>{}));

template <class T>
struct FriendEquality {
  T t;
  friend bool operator==(const FriendEquality&,
                         const FriendEquality&) = default;
};

static_assert(!noexcept(FriendEquality<Throwing>{} ==
                        FriendEquality<Throwing>{}));
static_assert(noexcept(FriendEquality<int>{} == FriendEquality<int>{}));

template <class T>
constexpr bool nothrowEquality =
    noexcept(std::declval<const T&>() == std::declval<const T&>());

static_assert(!nothrowEquality<Equality<Throwing>>);
static_assert(nothrowEquality<Equality<int>>);

template <class T>
struct ThreeWay {
  T t;
  auto operator<=>(const ThreeWay&) const = default;
};

static_assert(noexcept(ThreeWay<double>{} <=> ThreeWay<double>{}));

template <class T>
struct Strong {
  T t;
  std::strong_ordering operator<=>(const Strong&) const = default;
};

static_assert(noexcept(Strong<int>{} <=> Strong<int>{}));

struct ThrowingEquality {
  int v;
  bool operator==(const ThrowingEquality&) const noexcept(false) {
    return true;
  }
  std::strong_ordering operator<=>(const ThrowingEquality&) const noexcept {
    return std::strong_ordering::equal;
  }
};

static_assert(!noexcept(ThreeWay<ThrowingEquality>{} ==
                        ThreeWay<ThrowingEquality>{}));
static_assert(noexcept(ThreeWay<ThrowingEquality>{} <=>
                       ThreeWay<ThrowingEquality>{}));

}  // namespace exception_specification

namespace deduction {

template <class T>
struct Mixed {
  T t;
  int i;
  auto operator<=>(const Mixed&) const = default;
};

static_assert(std::is_same_v<decltype(Mixed<double>{} <=> Mixed<double>{}),
                             std::partial_ordering>);
static_assert(std::is_same_v<decltype(Mixed<int>{} <=> Mixed<int>{}),
                             std::strong_ordering>);
static_assert(Mixed<double>{1.0, 2} < Mixed<double>{1.0, 3});

template <class T>
struct Outer {
  struct Inner {
    T v;
    auto operator<=>(const Inner&) const = default;
  };
};

static_assert(
    std::is_same_v<decltype(Outer<float>::Inner{} <=> Outer<float>::Inner{}),
                   std::partial_ordering>);

}  // namespace deduction
