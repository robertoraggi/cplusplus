// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct Variadic {
  template <class... Ts>
  Variadic(Ts&&...) {}
};

struct ExplicitVariadic {
  template <class... Ts>
  explicit ExplicitVariadic(Ts&&...) {}
};

struct DefaultedThenPack {
  template <class... Ts>
  DefaultedThenPack(int = 0, Ts...) {}
};

struct VariadicMember {
  Variadic m;
  VariadicMember() = default;
};
static_assert(__is_constructible(VariadicMember));

struct ExplicitVariadicMember {
  ExplicitVariadic m;
  ExplicitVariadicMember() = default;
};
static_assert(__is_constructible(ExplicitVariadicMember));

struct ImplicitExplicitVariadicMember {
  ExplicitVariadic m;
};
static_assert(__is_constructible(ImplicitExplicitVariadicMember));

struct ExplicitVariadicBase : ExplicitVariadic {
  ExplicitVariadicBase() = default;
};
static_assert(__is_constructible(ExplicitVariadicBase));

struct DefaultedThenPackMember {
  DefaultedThenPack m;
};
static_assert(__is_constructible(DefaultedThenPackMember));

struct ExplicitVariadicArray {
  ExplicitVariadic m[2];
  ExplicitVariadicArray() = default;
};
static_assert(__is_constructible(ExplicitVariadicArray));
