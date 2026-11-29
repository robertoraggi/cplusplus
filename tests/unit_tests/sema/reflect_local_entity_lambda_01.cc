// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <meta>

struct Pair {
  int first;
  int second;
};

void reflectStaticBinding() {
  static auto [first, second] = Pair{1, 2};
  [] { (void)^^first; }();
}

void reflectAutomaticBinding() {
  auto [first, second] = Pair{1, 2};
  [] { (void)^^first; }();
  // expected-error@-1 {{reflection names a local entity across a lambda scope}}
}

void reflectAutomaticVariable() {
  int local = 0;
  [=] { (void)^^local; }();
  // expected-error@-1 {{reflection names a local entity across a lambda scope}}
}
