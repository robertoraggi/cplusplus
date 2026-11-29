// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s --check-prefix=DARWIN
// RUN: %cxx --target=aarch64-linux-gnu -emit-llvm %s -o - | %filecheck %s --check-prefix=LINUX
// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s --check-prefix=X86

// DARWIN-DAG: define void @_Z5empty1SIiE()
// DARWIN-DAG: define void @_Z5value1NIiE(i64 %{{.*}})
// DARWIN-DAG: define void @_Z7derived1DIiE()
// LINUX-DAG: define dso_local void @_Z5empty1SIiE(i64 %{{.*}})
// LINUX-DAG: define dso_local void @_Z5value1NIiE(i64 %{{.*}})
// LINUX-DAG: define dso_local void @_Z7derived1DIiE(i64 %{{.*}})
// X86-DAG: define dso_local void @_Z5empty1SIiE()
// X86-DAG: define dso_local void @_Z5value1NIiE(i32 %{{.*}})
// X86-DAG: define dso_local void @_Z7derived1DIiE()

template <class T>
struct S {};

template <class T>
struct N {
  T value;
};

struct Base {};

template <class T>
struct D : Base {};

void empty(S<int>) {}
void value(N<int>) {}
void derived(D<int>) {}
