// RUN: %cxx --target=arm64-apple-macosx14.0.0 -verify -fsyntax-only %s
// RUN: %cxx --target=x86_64-unknown-linux-gnu -verify -fsyntax-only %s
// expected-no-diagnostics

static_assert(1.00048828125f16 == 1.0f16);
static_assert(1.00048828125000000000001f16 == 0x1.004p0f16);
