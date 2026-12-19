// RUN: %cxx -target x86_64-linux -std=c++20 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx -target aarch64-linux -std=c++20 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx -target arm64-apple-macosx -std=c++20 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx -target wasm32-wasi -std=c++20 -emit-llvm %s -o - | %filecheck %s

struct Base {
  Base(int, ...);
};

struct Member {
  Member();
};

struct Direct : Base {
  using Base::Base;
  Member member;
};

struct Indirect : Direct {
  using Direct::Direct;
};

struct Virtual : virtual Base {
  using Base::Base;
};

struct Derived : Virtual {
  using Virtual::Virtual;
};

void direct() { Indirect object(1, 2, 3.0); }

void throughVirtualBase() { Derived object(4, 5); }

// CHECK-NOT: define {{.*}}CI1
// CHECK-LABEL: define {{.*}}@_ZN7VirtualCI24BaseEiz(ptr {{[^,]*}}, ptr {{[^,]*}})
// CHECK-NOT: define {{.*}}CI1
// CHECK-LABEL: define {{.*}}@_Z18throughVirtualBasev()
// CHECK: call {{.*}}@_ZN4BaseC2Eiz(ptr {{.*}}, i32 4, {{.*}}5)
// CHECK: call {{.*}}@_ZN7VirtualCI24BaseEiz(ptr {{[^,]*}}, ptr {{.*}}@_ZTT7Derived
// CHECK-LABEL: define {{.*}}@_Z6directv()
// CHECK: call {{.*}}@_ZN4BaseC2Eiz(ptr {{.*}}, i32 1, {{.*}}2, {{.*}}3
// CHECK: call {{.*}}@_ZN6MemberC1Ev(
// CHECK-NOT: define {{.*}}CI1
