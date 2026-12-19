// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
struct K {
  T t;
  auto d() -> void;
  auto s() -> unsigned long;
  auto g() const -> decltype(this);
  // expected-error@+1 {{invalid application of 'sizeof' to an incomplete type 'K<X>'}}
  auto h() -> decltype(sizeof(*this));
  constexpr auto f() -> int;
};

template <class T>
// expected-error@+1 {{qualified name 'd' does not correspond to any declaration nominable in 'K<T>'}}
auto K<T>::d() -> decltype(sizeof(*this), void()) {}

template <class T>
// expected-error@+1 {{qualified name 's' does not correspond to any declaration nominable in 'K<T>'}}
auto K<T>::s() -> decltype(sizeof(*this)) {
  return 0;
}

template <class T>
auto K<T>::g() const -> decltype(this) {
  return this;
}

template <class T>
constexpr auto K<T>::f() -> int {
  static_assert(sizeof(*this) == sizeof(T));
  if constexpr (sizeof(*this) > 1) return 2;
  return 1;
}

struct X {
  char c[3];
};

// expected-note@+1 {{in instantiation of template class 'K<X>' requested here}}
static_assert(__is_same(decltype(K<X>().g()), const K<X>*));
static_assert(K<X>().f() == 2);
