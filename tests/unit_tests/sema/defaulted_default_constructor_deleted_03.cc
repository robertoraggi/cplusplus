// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct Ambiguous {
  Ambiguous(int = 0);
  Ambiguous(long = 0);
};

struct AmbiguousMember {
  Ambiguous m;
  AmbiguousMember() = default;
};
static_assert(!__is_constructible(AmbiguousMember));

struct DeletedVariadic {
  template <class... Ts>
  DeletedVariadic(Ts...) = delete;
};

struct DeletedVariadicMember {
  DeletedVariadic m;
  DeletedVariadicMember() = default;
};
static_assert(!__is_constructible(DeletedVariadicMember));

class PrivateVariadic {
  template <class... Ts>
  PrivateVariadic(Ts...) {}
};

struct PrivateVariadicMember {
  PrivateVariadic m;
  PrivateVariadicMember() = default;
};
static_assert(!__is_constructible(PrivateVariadicMember));

struct NonEmptyPack {
  template <class... Ts>
    requires(sizeof...(Ts) > 0)
  NonEmptyPack(Ts...) {}
};

struct NonEmptyPackMember {
  NonEmptyPack m;
  NonEmptyPackMember() = default;
};
static_assert(!__is_constructible(NonEmptyPackMember));

struct PreferNonTemplate {
  PreferNonTemplate();
  template <class... Ts>
  PreferNonTemplate(Ts...) = delete;
};

struct PreferNonTemplateMember {
  PreferNonTemplate m;
  PreferNonTemplateMember() = default;
};
static_assert(__is_constructible(PreferNonTemplateMember));
