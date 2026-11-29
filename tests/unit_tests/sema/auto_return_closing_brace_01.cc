// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto discardedOnly() {
  if constexpr (false) return 1;
}

static_assert(__is_same(decltype(discardedOnly()), void));

template <class T>
auto discardedOnlyInTemplate(T) {
  if constexpr (false) return T{};
}

static_assert(__is_same(decltype(discardedOnlyInTemplate(1)), void));

const auto constAuto() {}

static_assert(__is_same(decltype(constAuto()), void));

decltype(auto) decltypeAuto() {}

static_assert(__is_same(decltype(decltypeAuto()), void));

auto lambda = [] {};

static_assert(__is_same(decltype(lambda()), void));
