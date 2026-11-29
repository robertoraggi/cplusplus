// RUN: %cxx -verify -fsyntax-only %s

int _Alignas(8) x;
_Alignas(16) char y;

struct S {
  char c;
  int _Alignas(8) m;
};

static_assert(sizeof(S) == 16);
static_assert(alignof(S) == 8);

template <class T>
struct X {
  char c;
  T _Alignas(8) m;
};

static_assert(sizeof(X<int>) == 16);

int alignas(8) v;  // expected-error {{'alignas' attribute cannot be applied to a type}}
