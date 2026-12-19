// RUN: %cxx -toolchain macos -std=c++26 -S -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}

extern const int v;
const int v = 5;

struct A {
  static const int s;
};

const int A::s = 6;

template <class T>
struct K {
  static const int s;
  static const T t;
};

template <class T>
const int K<T>::s = 7;

template <class T>
const T K<T>::t = T(8);

int use() { return v + A::s + K<long>::s + K<char>::t; }

// CHECK-NOT: @_ZN1KIlE1sE =
// CHECK-NOT: @_ZN1KIcE1tE =
// CHECK-LABEL: define {{.*}}i32 @_Z3usev()
// CHECK-NOT: load {{.*}}ptr @
// CHECK: ret i32
// CHECK-NOT: @_ZN1KIlE1sE =
// CHECK-NOT: @_ZN1KIcE1tE =
