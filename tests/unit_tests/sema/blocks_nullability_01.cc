// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -verify -fsyntax-only %s
// RUN: %cxx --target=arm64-apple-macosx -verify -fsyntax-only -xc %s

typedef void (^B)(void);

B _Nonnull b1 = 0;
_Nullable B b2;
void (^_Nonnull b3)(int) = 0;
int (^_Nullable const b4)(char) = 0;
void f(void (^_Nonnull)(void));

#ifdef __cplusplus
static_assert(__is_same(B _Nonnull, B));
#endif

// expected-error@+1 {{nullability qualifier '_Nullable' conflicts with '_Nonnull'}}
void (^_Nonnull _Nullable b5)(void);

// expected-warning@+1 {{duplicate nullability qualifier '_Nonnull'}}
int (^_Nonnull _Nonnull b6)(void);

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'void'}}
void _Nonnull (^b7)(void);
