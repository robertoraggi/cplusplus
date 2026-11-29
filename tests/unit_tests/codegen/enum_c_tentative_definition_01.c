// RUN: %cxx -xc --target=arm64-apple-darwin -O2 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx -xc --target=arm64-apple-darwin -O2 -emit-llvm %s -o - | %filecheck %s --check-prefix=WIDE

struct Later tentative_structure;
enum LaterEnumeration tentative_enumeration;

struct Later {
  int x;
  long y;
};

enum LaterEnumeration { later_a = 7 };

enum Wide { wide_a = 0x100000000 };

int unsigned_arithmetic(void) {
  enum LaterEnumeration value = 0;
  return value - 1 > 0;
}

unsigned long wide_value(void) { return wide_a; }

// CHECK-DAG: @tentative_structure = {{.*}}global %Later zeroinitializer
// CHECK-DAG: @tentative_enumeration = {{.*}}global i32 0
// CHECK: define {{.*}}i32 @unsigned_arithmetic()
// CHECK-NEXT: ret i32 1

// WIDE: define {{.*}}i64 @wide_value()
// WIDE-NEXT: ret i64 4294967296
