// RUN: %cxx --target=arm64-apple-macosx -std=c23 -verify -fsyntax-only %s
// RUN: %cxx --target=aarch64-linux-gnu -std=c17 -verify -fsyntax-only %s
// expected-no-diagnostics

int i;
float f;
int* p;
_Bool b;

_Static_assert(sizeof(1 < 2) == sizeof(int), "relational");
_Static_assert(sizeof(i == i) == sizeof(int), "equality");
_Static_assert(sizeof(i != i) == sizeof(int), "inequality");
_Static_assert(sizeof(p == p) == sizeof(int), "pointer equality");
_Static_assert(sizeof(p < p) == sizeof(int), "pointer relational");
_Static_assert(sizeof(i && i) == sizeof(int), "logical and");
_Static_assert(sizeof(i || i) == sizeof(int), "logical or");
_Static_assert(sizeof(!i) == sizeof(int), "logical negation");
_Static_assert(_Generic(f >= f, int: 1, default: 0), "floating relational");
_Static_assert(_Generic(!f, int: 1, default: 0), "floating negation");
_Static_assert(_Generic(b == b, int: 1, default: 0), "_Bool equality");
_Static_assert(_Generic(!!b, int: 1, default: 0), "double negation");
_Static_assert(_Generic(__builtin_isgreater(1.0, 2.0), int: 1, default: 0),
               "isgreater");
_Static_assert((1 < 2) + (2 < 1) == 1, "values");
_Static_assert(__builtin_isless(1.0, 1.0000000001), "double precision");

int select(int a, int c) { return (a < c) ? !a : (a == c) * 2; }
