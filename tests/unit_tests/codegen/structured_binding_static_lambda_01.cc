// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O0 %s -o %t0 && %t0 %}
// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O2 %s -o %t2 && %t2 %}
// RUN: %if linker && wasmtime %{ %cxx -toolchain wasm32 -flink -O0 %s -o %t0.wasm && %wasmtime %t0.wasm %}

struct Pair {
  int first;
  int second;
};

auto next() -> int {
  static auto [count, step] = Pair{0, 2};
  auto advance = [] { count += step; };
  advance();
  return count;
}

auto main() -> int {
  if (next() != 2) return 1;
  if (next() != 4) return 2;
  int array[2] = {5, 6};
  static auto [first, second] = array;
  if ([] { return first + second; }() != 11) return 3;
  return 0;
}
