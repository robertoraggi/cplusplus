// RUN: %cxx --target=arm64-apple-macosx -std=c++20 -fsyntax-only %s

static_assert(__is_same(decltype(__builtin_isgreater(1.0, 2.0)), int));
static_assert(__is_same(decltype(__builtin_isgreaterequal(1.0, 2.0)), int));
static_assert(__is_same(decltype(__builtin_isless(1.0, 2.0)), int));
static_assert(__is_same(decltype(__builtin_islessequal(1.0, 2.0)), int));
static_assert(__is_same(decltype(__builtin_islessgreater(1.0, 2.0)), int));
static_assert(__is_same(decltype(__builtin_isunordered(1.0, 2.0)), int));
static_assert(__is_same(decltype(1.0 < 2.0), bool));
static_assert(__builtin_isless(1.0, 1.0000000001));
static_assert(!__builtin_isless(1.0f, 1.0000000001f));
