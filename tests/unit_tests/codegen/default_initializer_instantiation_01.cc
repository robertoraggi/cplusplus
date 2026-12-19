// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s --check-prefix=UNUSED

template <class T>
int used(T value) {
  return value;
}

template <class T>
int unused(T value) {
  return value;
}

struct Object {
  Object(int = used(1), int = used('c'));
};

struct Members {
  int first = used(1.0);
  int second = unused(1);
  Members() : second(2) {}
};

void declared(int = unused('c'));
void called(int = used(2L));

// CHECK-DAG: define linkonce_odr i32 @_Z4usedIiEiT_(
// CHECK-DAG: define linkonce_odr i32 @_Z4usedIcEiT_(
// CHECK-DAG: define linkonce_odr i32 @_Z4usedIdEiT_(
// CHECK-DAG: define linkonce_odr i32 @_Z4usedIlEiT_(

// UNUSED-NOT: @_Z6unused

void use() {
  Object object;
  Members members;
  called();
}
