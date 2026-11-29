// RUN: %cxx --target=x86_64-linux-gnu -verify -fsyntax-only %s
// RUN: %cxx -toolchain wasm32 -verify -fsyntax-only %s

// expected-no-diagnostics

__float128 value;
