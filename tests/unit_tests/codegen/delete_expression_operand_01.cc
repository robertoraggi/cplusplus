// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O0 %s -o %t0 && %t0 %}
// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O2 %s -o %t2 && %t2 %}
// RUN: %if linker && wasmtime %{ %cxx -toolchain wasm32 -flink -O0 %s -o %t0.wasm && %wasmtime %t0.wasm %}

struct Counted {
  int* destroyed;
  ~Counted() { ++*destroyed; }
};

struct Holder {
  Counted* pointer;
  operator Counted*() { return pointer; }
};

int main() {
  int destroyed = 0;

  Counted* single = new Counted{&destroyed};
  delete static_cast<Counted*&&>(single);
  if (destroyed != 1) return 1;

  Holder holder{new Counted{&destroyed}};
  delete holder;
  if (destroyed != 2) return 2;

  Counted* array = new Counted[3]{{&destroyed}, {&destroyed}, {&destroyed}};
  Counted*& reference = array;
  delete[] reference;
  if (destroyed != 5) return 3;

  return 0;
}
