// RUN: %cxx -std=c17 -verify -fsyntax-only %s
// RUN: %cxx -std=c23 -verify -fsyntax-only %s

// expected-no-diagnostics

#if __STDC_VERSION__ >= 202311L
static_assert(_Generic(u8"hi", unsigned char*: 1, char*: 0));
static_assert(_Generic(u8'a', unsigned char: 1, char: 0, int: 0));
#else
_Static_assert(_Generic(u8"hi", char*: 1, unsigned char*: 0), "");
#endif
