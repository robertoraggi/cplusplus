// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck --check-prefixes=CHECK,CXX %s
// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck --check-prefixes=CHECK,CXX %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck --check-prefixes=CHECK,CXX %s
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=aarch64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}

// CHECK-DAG: define linkonce_odr {{.*}}@_ZZZ2g2vENKUlT_iE_clIiEEDaS_iEd_NKUliE_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g2vENKUlT_iE_clIiEEDaS_i(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g2vENKUliE0_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZZ2g5vENKUlTyT_iE_clIiEEDaS_iEd_NKUliE_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g5vENKUlTyT_iE_clIiEEDaS_i(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g5vENKUliE0_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZZ2g3vENKUliDpT_E_clIJEEEDaiS0_Ed_NKUliE_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g3vENKUliDpT_E_clIJEEEDaiS0_(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g3vENKUliE0_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZZ2g8vENKUlTyT_iE_clIiEEDaS_iEd_NKUliE_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g8vENKUlT_E_clIiEEDaS_(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ3gl4IiEivENKUliE_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ3gl4IiEivENKUliE0_clEi(
// CXX-DAG: define linkonce_odr {{.*}}@_ZZ3gl4IiEivENKUliE1_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2gnvENKUliE_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2gnvENKUliE0_clEi(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g4vENKUlvE_clEv(
// CHECK-DAG: define linkonce_odr {{.*}}@_ZZ2g4vENKUlvE0_clEv(
// CXX-DAG: define internal {{.*}}@"_ZNK3$_{{[0-9]+}}clEi"(
// CXX-DAG: define internal {{.*}}@"_ZNK3$_{{[0-9]+}}clEi"(
// CXX-DAG: define internal {{.*}}@"_ZNK3$_{{[0-9]+}}clEi"(

volatile int v = 0;

inline int g2() {
  auto l = [](auto a, int k = [](int) { return v + 7; }(1)) {
    return a + k + v + 70;
  };
  auto m = [](int y) { return y + v + 8; };
  return l(1) + m(1);
}

inline int g5() {
  auto l = []<class T>(T a, int k = [](int) { return v + 13; }(1)) {
    return a + k + v + 130;
  };
  auto m = [](int y) { return y + v + 14; };
  return l(1) + m(1);
}

inline int g3() {
  auto l = [](int k = [](int) { return v + 9; }(1), auto... a) {
    return k + v + 90;
  };
  auto m = [](int y) { return y + v + 10; };
  return l() + m(1);
}

inline int g8() {
  auto l = []<class T>(T a, int k = [](int) { return v + 15; }(1)) {
    return a + k + v + 150;
  };
  auto m = [](auto y) { return y + v + 16; };
  return l(1) + m(1);
}

inline int gn() {
  auto l = [](int k = [](int) { return v + 21; }(1)) { return k; };
  return l();
}

template <class T>
inline int gl4() {
  auto l = [](int k = [](int) { return v + 11; }(1)) { return k + v + 110; };
  auto m = [](int y) { return y + v + 12; };
  return l() + m(1);
}

inline int g4() {
  int bef(int i = [] { return 1; }());
  return [=] { return bef() + v; }();
}

inline int af(auto a, int k = [](int) { return v + 17; }(1)) {
  return a + k + v + 170;
}

template <class T>
inline int tf(T a, int k = [](int) { return v + 18; }(1)) {
  return a + k + v + 180;
}

inline int nf(int a, int k = [](int) { return v + 19; }(1)) {
  return a + k + v + 190;
}

int bef(int i) { return i; }

int use() {
  return g2() + g5() + g3() + g8() + gn() + gl4<int>() + g4() + af(1) + tf(1) +
         nf(1);
}
