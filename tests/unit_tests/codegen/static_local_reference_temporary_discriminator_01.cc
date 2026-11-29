// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

struct G {
  G();
  ~G();
  int x;
};

inline int f(bool b) {
  if (b) {
    static G g;
    static const int& r = 1 + b;
    return g.x + r;
  }
  static G g;
  static const int& r = 2 + b;
  return g.x + r;
}

int use() { return f(true); }

// CHECK-DAG: @_ZZ1fbE1g = linkonce_odr global
// CHECK-DAG: @_ZGVZ1fbE1g = linkonce_odr global
// CHECK-DAG: @_ZZ1fbE1g_0 = linkonce_odr global
// CHECK-DAG: @_ZGVZ1fbE1g_0 = linkonce_odr global
// CHECK-DAG: @_ZZ1fbE1r = linkonce_odr global
// CHECK-DAG: @_ZGRZ1fbE1r_ = linkonce_odr global
// CHECK-DAG: @_ZZ1fbE1r_0 = linkonce_odr global
// CHECK-DAG: @_ZGRZ1fbE1r_0_ = linkonce_odr global
