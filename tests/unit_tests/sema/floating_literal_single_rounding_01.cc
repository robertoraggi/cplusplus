// RUN: %cxx --target=arm64-apple-macosx14.0.0 -verify -fsyntax-only %s
// RUN: %cxx --target=wasm32-unknown-wasi -verify -fsyntax-only %s
// RUN: %cxx --target=spirv64-unknown-unknown -verify -fsyntax-only %s
// expected-no-diagnostics

static_assert(1.000000059604644775390625f == 1.0f);
static_assert(1.0000000596046447753906251f == 0x1.000002p0f);
static_assert(1.0000000596046447753906249999f == 1.0f);
static_assert(1.000000178813934326171875f == 0x1.000004p0f);
static_assert(1.0000001788139343261718749999f == 0x1.000002p0f);
static_assert(0x1.000001000000000000001p0f == 0x1.000002p0f);
static_assert(0x1.000000fffffffffffffffp0f == 1.0f);
static_assert(7.0064923216240854e-46f == 0x1p-149f);
static_assert(7.006492321624085354618e-46f == 0.0f);
static_assert(3.4028235677973366e38f == 0x1.fffffep127f);
static_assert(1.000000000000000111022302462515654042363166809082031251 == 0x1.0000000000001p0);
static_assert(1.00000000000000011102230246251565404236316680908203125 == 1.0);
