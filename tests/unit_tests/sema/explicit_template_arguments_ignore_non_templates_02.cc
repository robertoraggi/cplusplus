// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

int h(int);

template <class T>
long h(T);

struct S {
  int m(int);

  template <class T>
  long m(T);
};

void picksTheTemplateWithAnEmptyArgumentList(S s) {
  static_assert(__is_same(decltype(h(1)), int));
  static_assert(__is_same(decltype(h<>(1)), long));
  static_assert(__is_same(decltype(s.m(1)), int));
  static_assert(__is_same(decltype(s.m<>(1)), long));
  static_assert(__is_same(decltype(s.template m<>(1)), long));
}
