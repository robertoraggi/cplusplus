// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct A {
  const int* p;
  constexpr A(const int& c) : p(&c) {}
};

struct B : virtual A {
  bool same;
  constexpr B(int count) : A(count), same(p == &count) {}
};

constexpr auto bindsTheConstructorParameter() -> bool {
  B b(41);
  return b.same;
}
static_assert(bindsTheConstructorParameter());

struct W {
  int a = 8;
  int b = 9;
};

struct V {
  int v;
  constexpr V(int x) : v(x) {}
};

struct M : virtual W, virtual V {
  constexpr M() : W{1, 2}, V(3) {}
};

struct N : M {
  constexpr N() : V(4) {}
};

constexpr auto mostDerivedInitializers() -> int {
  M m;
  N n;
  return m.a * 1000 + m.v * 100 + n.a * 10 + n.v;
}
static_assert(mostDerivedInitializers() == 1384);
