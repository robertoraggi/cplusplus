// RUN: %cxx -std=c++20 -verify -fsyntax-only %s

struct Counter {
  mutable int mutableValue;
  int value;
};

int takeReference(const int&);

void requiresCapture() {
  constexpr int value = 2;
  constexpr Counter counter{1, 3};
  auto address = [] {
    // expected-error@+1 {{variable 'value' cannot be implicitly captured in a lambda with no capture-default specified}}
    return &value;
  };
  auto reference = [] {
    // expected-error@+1 {{variable 'value' cannot be implicitly captured in a lambda with no capture-default specified}}
    return takeReference(value);
  };
  auto member = [] {
    // expected-error@+1 {{variable 'counter' cannot be implicitly captured in a lambda with no capture-default specified}}
    return counter.value;
  };
  (void)address;
  (void)reference;
  (void)member;
}

struct Key {
  int value;
  constexpr Key(const int& source) : value(source) {}
};

template <Key key>
struct KeyValue {};

void templateArgumentRequiresCapture() {
  constexpr int value = 2;
  [] {
    // expected-error@+1 {{variable 'value' cannot be implicitly captured in a lambda with no capture-default specified}}
    KeyValue<value> key;
  }();
}

struct ByValue {};
struct ByReference {};

template <int extent>
constexpr int select(ByValue) {
  return extent;
}

template <Key key>
constexpr int select(ByReference) {
  return key.value;
}

constexpr int selectedValue() {
  constexpr int extent = 7;
  return [] { return select<extent>(ByValue{}); }();
}

static_assert(selectedValue() == 7);

int selectedReference() {
  constexpr int extent = 7;
  // expected-error@+1 {{variable 'extent' cannot be implicitly captured in a lambda with no capture-default specified}}
  return [] { return select<extent>(ByReference{}); }();
}
