// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct Base {
  int value = 0;
};

template <class T>
struct Derived : Base<T> {
  using Base<T>::value;

  constexpr bool update() {
    int& writable = this->value;
    const int& readable = this->value;
    writable = 42;
    return &writable == &readable && readable == 42;
  }

  constexpr const int& read() const {
    const int& reference = (*this).value;
    return reference;
  }
};

static_assert(Derived<int>{}.update());
constexpr Derived<int> readOnly;
static_assert(&readOnly.read() == &readOnly.value);
