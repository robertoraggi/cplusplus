// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

int x;

using LvalueReference = int&;
using RvalueReference = int&&;

static_assert(__is_same(decltype(LvalueReference{x}), int&));
static_assert(__is_same(decltype(RvalueReference{1}), int&&));

int& bound = LvalueReference{x};

struct Base {
  int value;
};

struct Derived : Base {};

using BaseReference = Base&;
using ConstReference = const int&;
using ArrayReference = int (&)[3];

Derived derived;
int array[3];

static_assert(__is_same(decltype(BaseReference{derived}), Base&));
static_assert(__is_same(decltype(ConstReference{1}), const int&));
static_assert(__is_same(decltype(ArrayReference{array}), int (&)[3]));
