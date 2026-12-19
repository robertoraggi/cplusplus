// RUN: %cxx -toolchain macos -std=c++26 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,CXX
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,CXX
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}

template <class T>
struct K {
  static int s;
  template <class U>
  static int m;
};

template <class T>
extern int z;

struct C {
  template <class U>
  static int c;
};

int early() { return K<long>::s + K<long>::m<int> + z<int> + C::c<int>; }

template <class T>
int K<T>::s = 5;

template <class T>
template <class U>
int K<T>::m = 8;

template <class T>
int z = 6;

template <class U>
int C::c = 7;

int late() { return z<int>; }

int* both() {
  static int* p[] = {&z<int>};
  return p[0];
}

template <class T>
extern const int cz;

int constant() { return cz<int>; }

template <class T>
const int cz = 9;

template <class T>
extern int w;

extern template int w<int>;

constexpr int* q = &w<int>;

int* declared() { return q; }

template <class T>
int w = 3;

// CHECK-DAG: @_ZN1KIlE1sE = linkonce_odr {{.*}}global i32 5
// CHECK-DAG: @_ZN1KIlE1mIiEE = linkonce_odr {{.*}}global i32 8
// CHECK-DAG: @_Z1zIiE = linkonce_odr {{.*}}global i32 6
// CHECK-DAG: @_ZN1C1cIiEE = linkonce_odr {{.*}}global i32 7
// CHECK-DAG: @_ZZ4bothvE1p = internal {{.*}}global [1 x ptr] [ptr @_Z1zIiE]
// CHECK-DAG: @_Z1wIiE = external global i32
// CXX-DAG: @_Z2czIiE = linkonce_odr {{.*}}constant i32 9
