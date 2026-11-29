// RUN: %cxx -verify -fcheck %s

typedef __UINTPTR_TYPE__ uintptr_t;

struct S {
  int a;
  double b;
};

constexpr uintptr_t o1 = (uintptr_t)&((S*)0)->b;  // expected-error {{constexpr variable must be initialized}}
