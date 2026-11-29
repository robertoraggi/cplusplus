// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

#include <meta>
union U { int a; int b[2]; };
struct B { U u; };
consteval int f() {
  U u{.a = 1};
  u.[:^^U::b:][1] = 5;
  return u.b[1];
}
static_assert(f() == 5);
consteval int g() {
  B x{};
  (x.[:^^B::u:]).[:^^U::b:][0] = 7;
  return x.u.b[0];
}
static_assert(g() == 7);
consteval int h() {
  U u{.a = 1};
  ((u).[:^^U::b:])[1] = 3;
  return u.b[1];
}
static_assert(h() == 3);
