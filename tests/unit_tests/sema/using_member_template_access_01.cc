// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct Base {
 protected:
  template <class T>
  struct Token {
    T value;
  };
};

struct Exports : private Base {
 public:
  using Base::Token;
};

struct Derived : Exports {};

template <class T>
constexpr int read() {
  return Derived::Token<T>{42}.value;
}

static_assert(read<int>() == 42);

// expected-error@+1 {{'Token' is a protected member of 'Base'}}
Base::Token<int> inaccessible;
