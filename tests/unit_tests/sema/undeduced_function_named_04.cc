// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct S {
  auto member();
  static auto shared();
};

auto member = &S::member;
// expected-error@-1 {{cannot name 'member' while its placeholder type is undeduced}}
void (*shared)() = S::shared;
// expected-error@-1 {{cannot name 'shared' while its placeholder type is undeduced}}

void access(S s) {
  auto p = s.shared;
  // expected-error@-1 {{cannot name 'shared' while its placeholder type is undeduced}}
}
