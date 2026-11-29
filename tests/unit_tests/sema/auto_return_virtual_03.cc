// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

template <class T>
struct Box {
  virtual auto get() { return T{}; }
  // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}
};

Box<int> box;

struct U {
  virtual auto get() const;
  // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}
};

auto U::get() const { return 1; }
