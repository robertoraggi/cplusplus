// RUN: %cxx --target=aarch64-linux-gnu -verify -fsyntax-only %s
// expected-no-diagnostics

#define TYPE_IS(e, t) _Static_assert(_Generic(e, t: 1, default: 0), #e)

TYPE_IS(1.0if16, _Complex _Float16);
TYPE_IS(1.0f16i, _Complex _Float16);
