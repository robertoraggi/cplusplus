// RUN: %cxx -verify -fsyntax-only %s

auto l1 = []() requires true { return 1; };  // expected-error {{non-templated function cannot have a requires clause}}

int f() {
  return []() requires true { return 1; }();  // expected-error {{non-templated function cannot have a requires clause}}
}

struct S {
  int m = []() requires true { return 1; }();  // expected-error {{non-templated function cannot have a requires clause}}
};

auto l2 = [](auto) requires true { return 1; };

template <class T>
int g() {
  return []() requires(sizeof(T) > 0) { return 1; }();
}

int x = g<int>();
