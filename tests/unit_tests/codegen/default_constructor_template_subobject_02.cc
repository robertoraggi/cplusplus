// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O0 %s -o %t0 && %t0 %}
// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O2 %s -o %t2 && %t2 %}
// RUN: %if linker && wasmtime %{ %cxx -toolchain wasm32 -flink -O0 %s -o %t0.wasm && %wasmtime %t0.wasm %}

int calls = 0;

struct ExplicitVariadic {
  int value = 0;
  template <class... Ts>
  explicit ExplicitVariadic(Ts&&...) : value(sizeof...(Ts) + 7) {
    ++calls;
  }
};

struct Member {
  ExplicitVariadic m;
  Member() = default;
};

struct ImplicitMember {
  ExplicitVariadic m;
};

struct Base : ExplicitVariadic {
  Base() = default;
};

struct DefaultedThenPack {
  int value = 0;
  template <class... Ts>
  DefaultedThenPack(int v = 3, Ts...) : value(v) {
    ++calls;
  }
};

struct DefaultedThenPackMember {
  DefaultedThenPack m;
};

int main() {
  Member a;
  ImplicitMember b;
  Base c;
  DefaultedThenPackMember d;
  ImplicitMember array[2];
  if (a.m.value != 7) return 1;
  if (b.m.value != 7) return 2;
  if (c.value != 7) return 3;
  if (d.m.value != 3) return 4;
  if (array[1].m.value != 7) return 5;
  return calls == 6 ? 0 : 6;
}
