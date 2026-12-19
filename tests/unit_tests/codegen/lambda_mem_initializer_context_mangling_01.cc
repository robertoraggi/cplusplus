// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=aarch64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}

// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1ElENKUliE_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1ElENKUliE0_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1IiEEPT_ENKUlPiE_clES3_(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1IiEEPT_ENKUlvE_clEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1EciEd_NKUlvE_clEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1EciENKUlvE_clEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZZN1SC1EciENKUlvE_clEvENKUlvE_clEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1EciENKUlTyT_E_clIiEEDaS0_(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1EsENKUlvE_clEv(
// CHECK-DAG: @_ZZZN1SC1EsENKUlvE_clEvE5calls = linkonce_odr
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1SC1EvENKUlvE_clEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZNK1S1wMUlvE_clEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZN1BIiEC1EiENKUlvE_clEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZZ5localvEN1LC1EvENKUlvE_clEv(
// CHECK-DAG: define internal {{.*}}@"_ZZN1SC1EiENK3$_0clEi"(
// CHECK-DAG: define internal {{.*}}@"_ZZN1SC1EiENK3$_1clEv"(
// CHECK-DAG: define internal {{.*}}@"_ZZ1fvENK3$_0clEv"(

struct S {
  int v, w = [] { return 7; }();
  S(int);
  S(long) : v([](int x) { return x; }(1)), w([](int x) { return x + 1; }(2)) {}
  template <class T>
  S(T* p) : v([](T* q) { return q != nullptr; }(p)), w([] { return 3; }()) {}
  S(char c, int k = [] { return 4; }())
      : v([=] { return [&] { return c + k; }(); }()),
        w([]<class U>(U u) { return u; }(5)) {}
  S(short) : v([] {
    static int calls;
    return ++calls;
  }()) {}
  S() try : v([] { return 6; }()) {
  } catch (...) {
  }
};

S::S(int a) : v([](int x) { return x; }(a)), w([&] { return a; }()) {}

template <class T>
struct B {
  T v;
  B(T t) : v([t] { return t; }()) {}
};

inline int local() {
  struct L {
    int v;
    L() : v([] { return 3; }()) {}
  };
  return L().v;
}

void f() { [] {}(); }

void use(int* p) {
  S s1(1);
  S s2(2L);
  S s3(p);
  S s4('c');
  S s5(short(1));
  S s6;
  B<int> b(1);
  local();
}
