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
    int& direct(this->value);
    int& directList{this->value};
    int& copyList = {this->value};
    const int& readable = this->value;
    writable = 42;
    return &writable == &direct && &writable == &directList &&
           &writable == &copyList && &writable == &readable && readable == 42;
  }

  constexpr const int& read() const {
    const int& reference = (*this).value;
    return reference;
  }
};

static_assert(Derived<int>{}.update());
constexpr Derived<int> readOnly;
static_assert(&readOnly.read() == &readOnly.value);

constexpr int sumTemporaries() {
  const int& direct(2);
  const int& directList{3};
  const int& copyList = {4};
  return direct + directList + copyList;
}

static_assert(sumTemporaries() == 9);
