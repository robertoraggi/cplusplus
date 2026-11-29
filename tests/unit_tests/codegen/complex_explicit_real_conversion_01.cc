// RUN: %cxx -fverify-ir -toolchain wasm32 -emit-llvm %s -o %t.ll

bool convert(_Complex double value) { return (double)value == 1.0; }
