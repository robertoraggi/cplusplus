// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

const int constant = 2;
int array[3];

using Reference = int&;
using ArrayReference = int (&)[3];

int& castAwayConst = Reference(constant);
int (&arrayAlias)[3] = ArrayReference(array);

static_assert(__is_same(decltype(Reference(constant)), int&));
static_assert(__is_same(decltype(ArrayReference(array)), int (&)[3]));
