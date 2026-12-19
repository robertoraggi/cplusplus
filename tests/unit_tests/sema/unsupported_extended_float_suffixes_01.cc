// RUN: %cxx --target=wasm32-wasip1 -std=c++26 -fsyntax-only -verify %s
// RUN: %cxx --target=wasm32-unknown-emscripten -std=c++26 -fsyntax-only -verify %s

auto single = 1.0f32;  // expected-error {{unsupported extended floating-point literal}}
auto twice = 0x1.2p0F64;  // expected-error {{unsupported extended floating-point literal}}
auto quad = 1.0F128;  // expected-error {{unsupported extended floating-point literal}}
auto half = 1.0F16;  // expected-error {{the target provides no _Float16 type}}
auto bfloat = 1.0bf16;  // expected-error {{the target provides no __bf16 type}}

static_assert(__is_same(decltype(1.0), double));
static_assert(__is_same(decltype(1.0f), float));
static_assert(__is_same(decltype(1.0L), long double));
