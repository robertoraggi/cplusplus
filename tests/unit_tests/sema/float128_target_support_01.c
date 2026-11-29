// RUN: %cxx --target=arm64-apple-macosx -verify -fsyntax-only %s
// RUN: %cxx --target=x86_64-apple-macosx -verify -fsyntax-only %s
// RUN: %cxx --target=aarch64-linux-gnu -verify -fsyntax-only %s
// RUN: %cxx --target=x86_64-pc-windows-msvc -verify -fsyntax-only %s

// expected-error@+1 {{the target provides no __float128 type}}
__float128 value;
