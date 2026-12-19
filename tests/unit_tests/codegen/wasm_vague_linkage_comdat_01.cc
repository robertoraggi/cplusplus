// RUN: %cxx -toolchain wasm32 -std=c++26 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=wasm32-wasip1 -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %if llvm-clang %{ %llvm_clang --target=wasm32-wasip1 -fvisibility=default -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}

// CHECK-DAG: $_Z6sharedv = comdat any
// CHECK-DAG: $_ZZ6sharedvE1n = comdat any
// CHECK-DAG: $_Z5twiceIiET_S0_ = comdat any
// CHECK-DAG: $_Z5twiceIlET_S0_ = comdat any
// CHECK-DAG: $_ZN1BC2Ev = comdat any
// CHECK-DAG: $_ZTV1B = comdat any
// CHECK-DAG: $_ZTI1B = comdat any
// CHECK-DAG: $_ZTS1B = comdat any
// CHECK-DAG: $_ZN1SIcE5valueE = comdat any
// CHECK-DAG: $_ZN1SIiE5valueE = comdat any
// CHECK-DAG: $_ZN1SIiEC5Ev = comdat any
// CHECK-DAG: $_ZN1SIiED5Ev = comdat any
// CHECK-DAG: @_ZZ6sharedvE1n = linkonce_odr global i32 0, comdat
// CHECK-DAG: @_ZTV1B = linkonce_odr {{.*}}, comdat
// CHECK-DAG: @_ZTS1B = linkonce_odr constant [3 x i8] c"1B\00", comdat
// CHECK-DAG: @_ZN1SIcE5valueE = linkonce_odr global i8 3, comdat
// CHECK-DAG: @_ZN1SIiE5valueE = weak_odr global i32 3, comdat
// CHECK-DAG: define linkonce_odr {{.*}}i32 @_Z6sharedv() {{.*}}comdat {
// CHECK-DAG: define linkonce_odr {{.*}}i32 @_Z5twiceIiET_S0_({{.*}}) {{.*}}comdat {
// CHECK-DAG: define weak_odr {{.*}}i32 @_Z5twiceIlET_S0_({{.*}}) {{.*}}comdat {
// CHECK-DAG: define weak_odr {{.*}}ptr @_ZN1SIiEC2Ev({{.*}}) {{.*}}comdat($_ZN1SIiEC5Ev) {

struct B {
  B() {}
  virtual ~B() {}
  virtual int f() { return 1; }
};
inline int shared() {
  static int n = 0;
  return ++n;
}
template <class T>
T twice(T v) {
  return v + v;
}
template <class T>
struct S {
  S() {}
  ~S() {}
  static T value;
};
template <class T>
T S<T>::value = T(3);
template struct S<int>;
template long twice<long>(long);
int use() {
  B b;
  S<char> s;
  return b.f() + shared() + twice(2) + S<char>::value;
}
