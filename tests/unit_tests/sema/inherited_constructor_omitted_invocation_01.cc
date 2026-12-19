// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

// expected-no-diagnostics

struct V {
  int v = 1;
  V() = default;
  constexpr V(int n) : v(n) {}
};

struct A : virtual V {
  using V::V;
  A() = delete;
  int a = 2;
};

constexpr int notEvaluated() { throw 1; }

struct B : A {
  constexpr B() : A(notEvaluated()) {}
};

struct C : B {};

static_assert(B{}.v == 1);
static_assert(B{}.a == 2);
static_assert(C{}.v == 1);

struct Delegating : virtual V {
  using V::V;
  constexpr Delegating(int* n) : Delegating(++*n) {}
};

struct DelegatingBase : Delegating {
  constexpr DelegatingBase(int* n) : Delegating(n) {}
};

constexpr int evaluations(bool completeObject) {
  int count = 0;
  if (completeObject) {
    Delegating object(&count);
    return object.v * 10 + count;
  }
  DelegatingBase object(&count);
  return object.v * 10 + count;
}

static_assert(evaluations(true) == 11);
static_assert(evaluations(false) == 10);

struct Variadic {
  int value;
  constexpr Variadic(int n, ...) : value(n) {}
};

struct VariadicBase : virtual Variadic {
  using Variadic::Variadic;
  int member = 3;
};

struct VariadicDerived : VariadicBase {
  using VariadicBase::VariadicBase;
};

static_assert(VariadicDerived(4, 5, 6).value == 4);
static_assert(VariadicDerived(4, 5, 6).member == 3);
