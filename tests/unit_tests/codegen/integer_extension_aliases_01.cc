// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=wasm32-wasip1 -std=c++26 -fexperimental-cxxir -emit-llvm %s -o - | %filecheck %s

__int64 abi(__int64 value) { return value; }
unsigned __int64 abi(unsigned __int64 value) { return value; }

template <class T>
T through(T value) {
  return abi(value);
}
template __int64 through(__int64);
template unsigned __int64 through(unsigned __int64);

// CHECK-DAG: define {{.*}}i64 @_Z3abix(i64
// CHECK-DAG: define {{.*}}i64 @_Z3abiy(i64
// CHECK-DAG: call {{.*}}i64 @_Z3abix(i64
// CHECK-DAG: call {{.*}}i64 @_Z3abiy(i64
