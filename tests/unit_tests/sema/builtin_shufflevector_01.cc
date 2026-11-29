// RUN: %cxx --target=arm64-apple-macosx -std=c++20 -verify -fsyntax-only %s

typedef __attribute__((vector_size(16))) int v4i;
typedef __attribute__((vector_size(16))) float v4f;
typedef __attribute__((vector_size(8))) int v2i;
typedef __attribute__((ext_vector_type(4))) int e4i;

static_assert(__is_same(decltype(__builtin_shufflevector(v4i(), v4i(), 0, 1, 2, 3)), v4i));
static_assert(__is_same(decltype(__builtin_shufflevector(v4i(), v4i(), 0, 1)), v2i));
static_assert(__is_same(decltype(__builtin_shufflevector(e4i(), e4i(), 0, 1)), int __attribute__((ext_vector_type(2)))));
static_assert(__is_same(decltype(__builtin_shufflevector(v4i(), v4i())), v4i));

constexpr v4i k = {1, 2, 3, 4};
constexpr v4i j = {5, 6, 7, 8};
static_assert(__builtin_shufflevector(k, k, 3, 2, 1, 0)[0] == 4);
static_assert(__builtin_shufflevector(k, j, 0, 4, 1, 7)[3] == 8);
static_assert(__builtin_shufflevector(k, v4i{5, 2, 0, 3})[0] == 2);  // expected-error {{static assertion expression is not an integral constant expression}}

void errors(v4i a, v4f b, v2i c, int n) {
  (void)__builtin_shufflevector(a, b, 0);  // expected-error {{the first two arguments to '__builtin_shufflevector' must have the same type}}
  (void)__builtin_shufflevector(a, c, 0);  // expected-error {{the first two arguments to '__builtin_shufflevector' must have the same type}}
  (void)__builtin_shufflevector(a, a, 8);  // expected-error {{index 8 of '__builtin_shufflevector' is outside the range [-1, 7]}}
  (void)__builtin_shufflevector(a, a, -2);  // expected-error {{index -2 of '__builtin_shufflevector' is outside the range [-1, 7]}}
  (void)__builtin_shufflevector(a, a, n);  // expected-error {{an index of '__builtin_shufflevector' must be an integral constant expression}}
  (void)__builtin_shufflevector(a);  // expected-error {{'__builtin_shufflevector' requires at least two arguments}}
  (void)__builtin_shufflevector(1, 2, 0);  // expected-error {{the first two arguments to '__builtin_shufflevector' must be vectors}}
  (void)__builtin_shufflevector(a, a, -1, 7);
}
