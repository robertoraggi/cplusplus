// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s

int initialize(int);
template <bool B>
int& select() {
  if constexpr (B) {
    static int value = initialize(1);
    return value;
  } else {
    static int value = initialize(2);
    return value;
  }
}
int& use() { return select<false>(); }

// CHECK-DAG: @_ZZ6selectILb0EERivE5value_0 = linkonce_odr dso_local global i32 0
// CHECK-DAG: @_ZGVZ6selectILb0EERivE5value_0 = linkonce_odr dso_local global i64 0
