// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct C {
  static auto s(int) -> void;
  static void n(int) noexcept;
  static void m(int) noexcept;
  template <class T>
  static auto st(T) -> void;
  auto i(int) const -> void;
};

// expected-error@+1 {{'this' cannot appear within the declaration of a static member function}}
auto C::s(int) -> decltype(sizeof(this), void()) {}

// expected-error@+1 {{'this' cannot appear within the declaration of a static member function}}
void C::n(int) noexcept(sizeof(this) > 0) {}

// expected-error@+1 {{'this' cannot appear within the declaration of a static member function}}
void C::m(int) noexcept([] { return sizeof(this) > 0; }()) {}

template <class T>
// expected-error@+1 {{'this' cannot appear within the declaration of a static member function}}
auto C::st(T) -> decltype(sizeof(this), void()) {}

template <>
// expected-error@+1 {{'this' cannot appear within the declaration of a static member function}}
auto C::st(long) -> decltype(sizeof(this), void()) {}

// expected-error@+1 {{'this' cannot appear within the declaration of a static member function}}
template auto C::st(int) -> decltype(sizeof(this), void());

auto C::i(int) const -> decltype(sizeof(this), void()) {}
