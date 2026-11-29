// RUN: %cxx -toolchain wasm32 -emit-llvm %s -o - | %filecheck %s

namespace std {
struct destroying_delete_t {
  explicit destroying_delete_t() = default;
};
}  // namespace std

struct Plain {
  ~Plain();
  void operator delete(Plain* p, std::destroying_delete_t);
};

void destroyPlain(Plain* p) { delete p; }

// CHECK-NOT: @_ZN5PlainD1Ev
// CHECK: call void @_ZN5PlaindlEPS_St19destroying_delete_t(ptr %{{[0-9]+}})
// CHECK-NOT: @_ZN5PlainD1Ev
