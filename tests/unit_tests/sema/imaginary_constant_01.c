// RUN: %cxx -verify -fsyntax-only %s

#include <complex.h>

#define TYPE_IS(e, t) _Static_assert(_Generic(e, t: 1, default: 0), #e)

TYPE_IS(2i, _Complex int);
TYPE_IS(2I, _Complex int);
TYPE_IS(2j, _Complex int);
TYPE_IS(2J, _Complex int);
TYPE_IS(2ui, _Complex unsigned);
TYPE_IS(2iu, _Complex unsigned);
TYPE_IS(2uli, _Complex unsigned long);
TYPE_IS(2uil, _Complex unsigned long);
TYPE_IS(2iul, _Complex unsigned long);
TYPE_IS(2lli, _Complex long long);
TYPE_IS(2ill, _Complex long long);
TYPE_IS(2illu, _Complex unsigned long long);
TYPE_IS(2ulli, _Complex unsigned long long);
TYPE_IS(0x10i, _Complex int);
TYPE_IS(0b10i, _Complex int);
TYPE_IS(0xffffffffi, _Complex unsigned);

TYPE_IS(1.0i, _Complex double);
TYPE_IS(1.0j, _Complex double);
TYPE_IS(1.0if, _Complex float);
TYPE_IS(1.0fi, _Complex float);
TYPE_IS(1.0iF, _Complex float);
TYPE_IS(1.0il, _Complex long double);
TYPE_IS(1.0li, _Complex long double);
TYPE_IS(1e3i, _Complex double);
TYPE_IS(0x1p3i, _Complex double);
TYPE_IS(.5i, _Complex double);
TYPE_IS(1.i, _Complex double);
TYPE_IS(I, _Complex float);

_Static_assert(__real__ 2.5i == 0 && __imag__ 2.5i == 2.5, "");
_Static_assert(__real__ 3i == 0 && __imag__ 3i == 3, "");
_Static_assert(__imag__(1.0 + 2.0 * I) == 2.0, "");

enum { FromFloatingConstant = (int)1.0i + 1 };
_Static_assert(FromFloatingConstant == 1, "");

// expected-error@+1 {{invalid integer-suffix 'lil'}}
int a = 2lil;
// expected-error@+1 {{invalid integer-suffix 'ii'}}
int b = 2ii;
// expected-error@+1 {{invalid floating-suffix 'ij'}}
double c = 1.0ij;
// expected-error@+1 {{invalid floating-suffix 'f1i6'}}
double d = 1.0f1i6;
// expected-error@+1 {{invalid integer-suffix '_x'}}
int e = 2_x;
