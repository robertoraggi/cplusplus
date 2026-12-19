// RUN: %cxx --target=arm64-apple-macosx15 -std=c++20 -emit-llvm %s -o %t.ll
// RUN: %filecheck --check-prefix=BASE %s --input-file=%t.ll
// RUN: %filecheck --check-prefix=ALIAS %s --input-file=%t.ll
// RUN: %filecheck --check-prefix=VIRTUAL %s --input-file=%t.ll

struct Other {
  virtual ~Other();
};
struct Base {
  virtual ~Base();
};
struct Derived : Other, Base {
  ~Derived();
};
typedef Base BaseAlias;

extern "C" void qualifiedBase(Derived* object) { object->Base::~Base(); }

extern "C" void qualifiedAlias(Base* object) { object->BaseAlias::~Base(); }

extern "C" void unqualifiedAlias(Base* object) { object->~BaseAlias(); }

// BASE-LABEL: @qualifiedBase(
// BASE: getelementptr {{.*}}%Derived, ptr %{{[0-9]+}}, i32 0, i32 1
// BASE: call {{.*}}@_ZN4BaseD1Ev(ptr
// BASE: {{^}}}

// ALIAS-LABEL: @qualifiedAlias(
// ALIAS: call {{.*}}@_ZN4BaseD1Ev(ptr
// ALIAS: {{^}}}

// VIRTUAL-LABEL: @unqualifiedAlias(
// VIRTUAL-NOT: @_ZN4BaseD
// VIRTUAL: call {{.*}}%{{[0-9]+}}(ptr
// VIRTUAL: {{^}}}
