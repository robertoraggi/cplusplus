// RUN: %cxx --target=arm64-apple-macosx -std=c++23 -emit-llvm %s -o %t.macos.ll
// RUN: %filecheck --check-prefix=EXPLICIT %s --input-file=%t.macos.ll
// RUN: %filecheck --check-prefix=DEDUCED %s --input-file=%t.macos.ll
// RUN: %filecheck --check-prefix=ENCLOSED %s --input-file=%t.macos.ll
// RUN: %filecheck --check-prefix=BASE %s --input-file=%t.macos.ll
// RUN: %filecheck --check-prefix=MEMBER %s --input-file=%t.macos.ll
// RUN: %cxx --target=x86_64-unknown-linux-gnu -std=c++23 -emit-llvm %s -o %t.linux.ll
// RUN: %filecheck --check-prefix=EXPLICIT %s --input-file=%t.linux.ll
// RUN: %filecheck --check-prefix=DEDUCED %s --input-file=%t.linux.ll
// RUN: %filecheck --check-prefix=ENCLOSED %s --input-file=%t.linux.ll
// RUN: %filecheck --check-prefix=BASE %s --input-file=%t.linux.ll
// RUN: %filecheck --check-prefix=MEMBER %s --input-file=%t.linux.ll
// RUN: %cxx --target=wasm32-wasip1 -std=c++23 -emit-llvm %s -o %t.wasm.ll
// RUN: %filecheck --check-prefix=EXPLICIT %s --input-file=%t.wasm.ll
// RUN: %filecheck --check-prefix=DEDUCED %s --input-file=%t.wasm.ll
// RUN: %filecheck --check-prefix=ENCLOSED %s --input-file=%t.wasm.ll
// RUN: %filecheck --check-prefix=BASE %s --input-file=%t.wasm.ll
// RUN: %filecheck --check-prefix=MEMBER %s --input-file=%t.wasm.ll

struct Frame {};
struct ElfFrame : Frame {};

struct Base {
  virtual ~Base();
  virtual const Frame* frame() const;
  virtual void function(int);
};

struct Derived : Base {
  const Frame* frame() const override;
  template <class T>
  const T* frame() const {
    return static_cast<const T*>(frame());
  }
  void function(auto) {}
};

template <class U>
struct Enclosing : Base {
  template <class T>
  void function(U) {}
};

extern "C" const ElfFrame* explicitArguments(const Derived& object) {
  return object.frame<ElfFrame>();
}

// EXPLICIT-LABEL: @explicitArguments(
// EXPLICIT: call ptr @_ZNK7Derived5frameI8ElfFrameEEPKT_v(ptr
// EXPLICIT: {{^}}}

extern "C" void deduced(Derived& object) { object.function(1); }

// DEDUCED-LABEL: @deduced(
// DEDUCED: call void @_ZN7Derived8functionIiEEvT_(ptr
// DEDUCED: {{^}}}

extern "C" void enclosed(Enclosing<int>& object) { object.function<char>(1); }

// ENCLOSED-LABEL: @enclosed(
// ENCLOSED: call void @_ZN9EnclosingIiE8functionIcEEvi(ptr
// ENCLOSED: {{^}}}

extern "C" void overridden(Derived& object) {
  static_cast<Base&>(object).function(1);
}

// BASE-LABEL: @overridden(
// BASE: call void %{{[0-9]+}}(ptr
// BASE: {{^}}}

// MEMBER-LABEL: @_ZNK7Derived5frameI8ElfFrameEEPKT_v(
// MEMBER: getelementptr inbounds ptr, ptr %{{[0-9]+}}, i32 2
// MEMBER: call ptr %{{[0-9]+}}(ptr
// MEMBER: {{^}}}
