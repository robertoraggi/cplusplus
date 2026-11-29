// RUN: %cxx -toolchain wasm32 -emit-llvm %s -o - | %filecheck %s

namespace impl {
int create_pass();
}

int make_pass() { return impl::create_pass(); }

namespace impl {
template <typename Derived>
struct PassBase {
  friend int create_pass() { return Derived::kCode; }
};
}  // namespace impl

struct ConcretePass : impl::PassBase<ConcretePass> {
  static constexpr int kCode = 77;
};

// CHECK-LABEL: define linkonce_odr i32 @_ZN4impl11create_passEv()
// CHECK: store i32 77
// CHECK-LABEL: define i32 @_Z9make_passv()
// CHECK: call i32 @_ZN4impl11create_passEv()
