// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

#include <meta>

alignas(32) int x;

struct S {
  alignas(16) int f;
} s;

static_assert(__alignof__(x) == 32);
static_assert(__alignof__((x)) == 32);
static_assert(__alignof__(s.f) == 16);
static_assert(__alignof__(s.[:^^S::f:]) == 16);
static_assert(__alignof__(x + 1) == alignof(int));
