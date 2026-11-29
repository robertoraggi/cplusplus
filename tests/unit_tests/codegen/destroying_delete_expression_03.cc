// RUN: %cxx -toolchain wasm32 -emit-llvm %s -o - | %filecheck %s

namespace std {
using size_t = decltype(sizeof(0));
struct destroying_delete_t {
  explicit destroying_delete_t() = default;
};
}  // namespace std

struct Sized {
  int value;
  ~Sized();
  void operator delete(Sized* p, std::destroying_delete_t, std::size_t size);
};

void destroySized(Sized* p) { delete p; }

// CHECK-NOT: @_ZN5SizedD1Ev
// CHECK: call void @_ZN5SizeddlEPS_St19destroying_delete_tm(ptr %{{[0-9]+}}, i32 4)
// CHECK-NOT: @_ZN5SizedD1Ev
