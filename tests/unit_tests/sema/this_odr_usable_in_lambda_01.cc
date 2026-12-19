// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct S {
  int h;
  auto g() const -> int;
  static auto sg() -> int;

  int k1 = [] { return sizeof(h); }();
  int k2 = [this] { return h; }();
  // expected-error@+1 {{'*this' cannot be implicitly captured in a lambda with no capture-default specified}}
  int k3 = [] { return h; }();

  S(int)
      // expected-error@+1 {{'*this' cannot be implicitly captured in a lambda with no capture-default specified}}
      : h([](int) { return h; }(0)) {}

  void unevaluated() {
    [] { return sizeof(h); }();
    [] { return sizeof(this); }();
    [] { return noexcept(g()); }();
    [] { return requires { h; }; }();
    [] { return sg(); }();
    [] { return &S::h; }();
  }

  void captured() {
    [*this] { return h; }();
    [=, this] { return h; }();
    [&] { return [=] { return [this] { return h; }(); }(); }();
    [] {
      struct L {
        int y;
        auto f() -> int { return y; }
      };
      return L{1}.f();
    }();
  }

  void member_call() {
    // expected-error@+1 {{'*this' cannot be implicitly captured in a lambda with no capture-default specified}}
    [] { return g(); }();
  }

  void nested_default() {
    // expected-error@+1 {{'*this' cannot be implicitly captured in a lambda with no capture-default specified}}
    [] { return [&] { return h; }(); }();
  }

  void explicit_this() {
    // expected-error@+1 {{'*this' cannot be implicitly captured in a lambda with no capture-default specified}}
    [] { (void)this; };
  }

  void nested_capture() {
    // expected-error@+1 {{'*this' cannot be implicitly captured in a lambda with no capture-default specified}}
    [] { return [this] { return 0; }(); }();
    // expected-error@+1 {{'*this' cannot be implicitly captured in a lambda with no capture-default specified}}
    [] { return [*this] { return 0; }(); }();
  }

  void with_parameters() {
    // expected-error@+1 {{'*this' cannot be implicitly captured in a lambda with no capture-default specified}}
    [](int) { return h; };
  }
};
