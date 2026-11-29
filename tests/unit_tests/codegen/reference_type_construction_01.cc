// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O0 %s -o %t0 && %t0 %}
// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O2 %s -o %t2 && %t2 %}
// RUN: %if linker && wasmtime %{ %cxx -toolchain wasm32 -flink -O0 %s -o %t0.wasm && %wasmtime %t0.wasm %}

struct Base {
  int value;
};

struct Derived : Base {};

using Reference = int&;
using RvalueReference = int&&;
using ConstReference = const int&;
using BaseReference = Base&;

int x = 1;
const int constant = 2;

auto main() -> int {
  Reference{x} = 5;
  if (x != 5) return 1;

  Derived derived{{7}};
  if (BaseReference{derived}.value != 7) return 2;
  BaseReference{derived}.value = 8;
  if (derived.value != 8) return 3;

  int&& bound = RvalueReference{3};
  if (bound != 3) return 4;
  if (ConstReference{4} != 4) return 5;

  int& alias = Reference(*const_cast<int*>(&constant));
  if (&alias != &constant) return 6;

  (Reference(x)) = 9;
  if (x != 9) return 7;

  return 0;
}
