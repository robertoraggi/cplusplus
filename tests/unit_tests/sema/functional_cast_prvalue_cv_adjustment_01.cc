// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

using ConstInt = const int;
using VolatileLong = volatile long;

static_assert(__is_same(decltype(ConstInt(1)), int));
static_assert(__is_same(decltype(ConstInt{1}), int));
static_assert(__is_same(decltype(VolatileLong(1)), long));

template <class T>
using Const = const T;

static_assert(__is_same(decltype(Const<int>(1)), int));

struct S {};

static_assert(__is_same(decltype(Const<S>()), const S));

using ConstVoid = const void;

static_assert(__is_same(decltype(ConstVoid()), void));
static_assert(__is_same(decltype(ConstVoid{}), void));
