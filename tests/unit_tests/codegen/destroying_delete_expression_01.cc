// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O0 %s -o %t0 && %t0 %}
// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O2 %s -o %t2 && %t2 %}
// RUN: %if linker && wasmtime %{ %cxx -toolchain wasm32 -flink -O0 %s -o %t0.wasm && %wasmtime %t0.wasm %}

namespace std {
using size_t = decltype(sizeof(0));
struct destroying_delete_t {
  explicit destroying_delete_t() = default;
};
inline constexpr destroying_delete_t destroying_delete{};
}  // namespace std

struct Plain {
  int* events;
  ~Plain() { *events += 1; }
  void operator delete(Plain* p, std::destroying_delete_t) {
    *p->events += 10;
    p->~Plain();
    ::operator delete(p);
  }
};

struct Sized {
  int* events;
  ~Sized() { *events += 1; }
  void operator delete(Sized* p, std::destroying_delete_t, std::size_t size) {
    *p->events += static_cast<int>(size) * 100;
    p->~Sized();
    ::operator delete(p);
  }
};

int main() {
  int events = 0;
  delete new Plain{&events};
  if (events != 11) return 1;

  events = 0;
  delete new Sized{&events};
  if (events != 1 + 100 * static_cast<int>(sizeof(Sized))) return 2;

  return 0;
}
