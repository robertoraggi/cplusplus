// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

#include <meta>

auto declared();
void deleted() = delete;

struct S {
  auto member();
};

constexpr auto function = ^^declared;
// expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
constexpr auto member = ^^S::member;
// expected-error@-1 {{cannot name 'member' while its placeholder type is undeduced}}
static_assert(std::meta::is_deleted(^^deleted));

void splice() {
  auto p = [:^^declared:];
  // expected-error@-1 {{cannot name 'declared' while its placeholder type is undeduced}}
}
