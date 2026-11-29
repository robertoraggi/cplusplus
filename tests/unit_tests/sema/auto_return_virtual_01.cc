// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
concept Any = true;

struct S {
  virtual auto plain() { return 1; }
  // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}

  virtual decltype(auto) decltypeAuto() { return 1; }
  // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}

  virtual auto* pointer() {
    // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}
    static int i;
    return &i;
  }

  virtual const auto& reference() {
    // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}
    static int i;
    return i;
  }

  virtual Any auto constrained() { return 1; }
  // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}

  virtual auto declaredOnly();
  // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}

  virtual auto trailing() -> int { return 1; }
};
