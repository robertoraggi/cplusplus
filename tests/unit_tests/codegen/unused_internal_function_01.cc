// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -O0 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -O0 -emit-llvm %s -o - | %filecheck %s --check-prefix=NOT

static int discarded_leaf() { return 1; }
static int discarded_root() { return discarded_leaf(); }

static int called() { return 2; }
static int addressed() { return 3; }
[[gnu::used]] static int retained() { return 4; }
[[gnu::constructor]] static void initialize() {}

extern "C" {
static int alias_target() { return 5; }
int alias_entry() __attribute__((alias("_ZL12alias_targetv")));
int call_entry() { return called(); }
auto address_entry() -> int (*)() { return addressed; }
}

// CHECK-DAG: @alias_entry = alias i32 (), ptr @_ZL12alias_targetv
// CHECK-DAG: call {{.*}}i32 @_ZL6calledv()
// CHECK-DAG: ptr @_ZL9addressedv, ptr
// CHECK-DAG: define internal {{.*}}i32 @_ZL6calledv()
// CHECK-DAG: define internal {{.*}}i32 @_ZL9addressedv()
// CHECK-DAG: define internal {{.*}}i32 @_ZL8retainedv()
// CHECK-DAG: define internal {{.*}}void @_ZL10initializev()
// CHECK-DAG: define internal {{.*}}i32 @_ZL12alias_targetv()

// NOT-NOT: @{{[-a-zA-Z$._0-9]*}}discarded
