// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct B {
  virtual int f();
  virtual int g();
  virtual int& h();
  int nonVirtual();
};

struct D : B {
  auto f() { return 1; }
  // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}

  auto g() override;
  // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}

  decltype(auto) h() {
    // expected-error@-1 {{a function declared with a return type that uses a placeholder type shall not be virtual}}
    static int i;
    return (i);
  }

  auto nonVirtual() { return 1; }
};
