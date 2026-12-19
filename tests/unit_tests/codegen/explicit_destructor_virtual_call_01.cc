// RUN: %cxx --target=arm64-apple-macosx15 -std=c++20 -emit-llvm %s -o %t.macos.ll
// RUN: %filecheck --check-prefix=POINTER %s --input-file=%t.macos.ll
// RUN: %filecheck --check-prefix=REFERENCE %s --input-file=%t.macos.ll
// RUN: %filecheck --check-prefix=OBJECT %s --input-file=%t.macos.ll
// RUN: %filecheck --check-prefix=DEPENDENT %s --input-file=%t.macos.ll
// RUN: %filecheck --check-prefix=THIS %s --input-file=%t.macos.ll
// RUN: %cxx --target=x86_64-unknown-linux-gnu -std=c++20 -emit-llvm %s -o %t.linux.ll
// RUN: %filecheck --check-prefix=POINTER %s --input-file=%t.linux.ll
// RUN: %filecheck --check-prefix=OBJECT %s --input-file=%t.linux.ll

struct Base {
  virtual ~Base();
  virtual void function();
  void member();
};

extern "C" void throughPointer(Base* object) { object->~Base(); }

// POINTER-LABEL: @throughPointer(
// POINTER-NOT: @_ZN4BaseD
// POINTER: call {{.*}}%{{[0-9]+}}(ptr
// POINTER: {{^}}}

extern "C" void throughReference(Base& object) { object.~Base(); }

// REFERENCE-LABEL: @throughReference(
// REFERENCE-NOT: @_ZN4BaseD
// REFERENCE: call {{.*}}%{{[0-9]+}}(ptr
// REFERENCE: {{^}}}

extern "C" void completeObject(Base object) { object.~Base(); }

// OBJECT-LABEL: @completeObject(
// OBJECT: call {{.*}}@_ZN4BaseD1Ev(ptr
// OBJECT: {{^}}}

template <class T>
void dependent(T* object) {
  object->~T();
}
template void dependent(Base*);

// DEPENDENT-LABEL: @_Z9dependentI4BaseEvPT_(
// DEPENDENT-NOT: @_ZN4BaseD
// DEPENDENT: call {{.*}}%{{[0-9]+}}(ptr
// DEPENDENT: {{^}}}

void Base::member() { this->~Base(); }

// THIS-LABEL: @_ZN4Base6memberEv(
// THIS-NOT: @_ZN4BaseD
// THIS: call {{.*}}%{{[0-9]+}}(ptr
// THIS: {{^}}}
