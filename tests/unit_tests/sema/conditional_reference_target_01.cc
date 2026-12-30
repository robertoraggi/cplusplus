// RUN: %cxx -std=c++26 -fsyntax-only -verify %s
// expected-no-diagnostics

struct Base {};
struct Derived : Base {};
struct Target {};

struct ToLvalue {
  operator Target&() const;
};
struct ToXvalue {
  operator Target&&() const;
};
struct ToPrvalue {
  operator Target() const;
};
struct ToConstLvalue {
  operator const Target&() const;
};
struct FromTarget {
  FromTarget(Target);
};

struct ToInt {
  operator int() const;
};
struct ToIntXvalue {
  operator int&&() const;
};

template <class T>
T value();
template <class T, class U>
using Conditional = decltype(false ? value<T>() : value<U>());

static_assert(__is_same(Conditional<Target&, ToLvalue>, Target&));
static_assert(__is_same(Conditional<ToLvalue, Target&>, Target&));
static_assert(__is_same(Conditional<const ToLvalue&, Target&>, Target&));
static_assert(__is_same(Conditional<const Target&, ToLvalue>, const Target&));
static_assert(
    __is_same(Conditional<const Target&, ToConstLvalue>, const Target&));
static_assert(__is_same(Conditional<Target&&, ToXvalue>, Target&&));

static_assert(__is_same(Conditional<Target&, ToPrvalue>, Target));
static_assert(__is_same(Conditional<Target, ToLvalue>, Target));
static_assert(__is_same(Conditional<Target, ToXvalue>, Target));
static_assert(__is_same(Conditional<const Target&, ToPrvalue>, const Target));
static_assert(__is_same(Conditional<Target&, FromTarget>, FromTarget));

static_assert(__is_same(Conditional<int&&, ToInt>, int));
static_assert(__is_same(Conditional<int&&, ToIntXvalue>, int&&));
static_assert(__is_same(Conditional<int, ToIntXvalue>, int));

static_assert(__is_same(Conditional<Base&, Derived>, Base));
static_assert(__is_same(Conditional<const Base&, Derived>, const Base));
static_assert(__is_same(Conditional<Base&&, Derived>, Base&&));
static_assert(__is_same(Conditional<Base&, Derived&>, Base&));
static_assert(__is_same(Conditional<Base&&, Derived&&>, Base&&));
static_assert(__is_same(Conditional<Base&, Derived&&>, Base));
static_assert(__is_same(Conditional<Base&&, Base>, Base));

int bindsReferences(Target& target, ToLvalue source) {
  Target& first = true ? target : ToLvalue{};
  Target& second = false ? target : source;
  return &first == &second;
}
