// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct ZeroWidth {
  int : 0;
};

struct Data {
  int m0;
};

struct AfterZeroWidthBase : ZeroWidth {
  int m0;
  ZeroWidth m1[3];
};
static_assert(!__is_standard_layout(AfterZeroWidthBase));

struct ReusesNoTailOfZeroWidthBase : AfterZeroWidthBase {
  char z;
};
static_assert(sizeof(ReusesNoTailOfZeroWidthBase) == 12);
static_assert(__builtin_offsetof(ReusesNoTailOfZeroWidthBase, z) == 8);

struct UnnamedBitFieldAfterBase : Data {
  int : 3;
};
static_assert(!__is_standard_layout(UnnamedBitFieldAfterBase));

struct ReusesNoTailOfUnnamedBitField : UnnamedBitFieldAfterBase {
  char z;
};
static_assert(sizeof(ReusesNoTailOfUnnamedBitField) == 12);
static_assert(__builtin_offsetof(ReusesNoTailOfUnnamedBitField, z) == 8);
