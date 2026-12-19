// RUN: %cxx --target=aarch64-linux-gnu -fexceptions -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -fexceptions -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=arm64-apple-macosx -fexceptions -emit-llvm %s -o - | %filecheck %s

struct Thrown {
  Thrown();
  Thrown(const Thrown&);
  ~Thrown();
};

union Variant {
  int i;
  ~Variant();
};

struct Guard {
  ~Guard();
};

int value();
void may();

int& local() {
  static int v = value();
  return v;
}

void throws() { throw Thrown(); }

int catchesScalar() noexcept {
  try {
    may();
  } catch (int i) {
    return i;
  }
  return 0;
}

int catchesPointer() noexcept {
  try {
    may();
  } catch (Thrown*) {
    return 1;
  }
  return 0;
}

int catchesClass() noexcept {
  try {
    may();
  } catch (const Thrown&) {
    return 1;
  }
  return 0;
}

int catchesUnion() noexcept {
  try {
    may();
  } catch (Variant) {
    return 1;
  }
  return 0;
}

int catchesAll() noexcept {
  try {
    may();
  } catch (...) {
    return 1;
  }
  return 0;
}

// CHECK-LABEL: define {{.*}}i32 @_Z10catchesAllv()
// CHECK: invoke void @__cxa_end_catch()
// CHECK-LABEL: define {{.*}}i32 @_Z12catchesUnionv()
// CHECK: invoke void @__cxa_end_catch()
// CHECK-LABEL: define {{.*}}i32 @_Z12catchesClassv()
// CHECK: invoke void @__cxa_end_catch()
// CHECK-LABEL: define {{.*}}i32 @_Z14catchesPointerv()
// CHECK-NOT: invoke void @__cxa_end_catch()
// CHECK: call void @__cxa_end_catch()
// CHECK-LABEL: define {{.*}}i32 @_Z13catchesScalarv()
// CHECK-NOT: invoke void @__cxa_end_catch()
// CHECK: call void @__cxa_end_catch()
// CHECK-LABEL: define {{.*}}void @_Z6throwsv()
// CHECK-NOT: invoke void @__cxa_free_exception(
// CHECK: call void @__cxa_free_exception(
// CHECK-LABEL: define {{.*}}ptr @_Z5localv()
// CHECK-NOT: invoke void @__cxa_guard_abort(
// CHECK: call void @__cxa_guard_abort(ptr @_ZGVZ5localvE1v)
