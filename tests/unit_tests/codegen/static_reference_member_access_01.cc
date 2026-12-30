// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S -o - %s | %filecheck %s

int object;

struct Plain {
  static constexpr int& constant = object;
  static int& reference;
};

template <class T>
struct Template {
  static constexpr int& constant = object;
  static int& reference;
};
template <class T>
int& Template<T>::reference = object;

// CHECK-DAG: @_ZN8TemplateIiE9referenceE = linkonce_odr constant ptr @object
// CHECK-NOT: @_ZN8TemplateIiE8constantE
// CHECK-NOT: @_ZN5Plain8constantE

// CHECK-LABEL: define ptr @_Z17templateReference8TemplateIiE(
// CHECK: [[BOUND:%[0-9]+]] = load ptr, ptr @_ZN8TemplateIiE9referenceE
// CHECK-NOT: load ptr, ptr [[BOUND]]
// CHECK: ret ptr

// CHECK-LABEL: define ptr @_Z16templateConstant8TemplateIiE(
// CHECK: store ptr @object
// CHECK: ret ptr

// CHECK-LABEL: define ptr @_Z14plainReferenceP5Plain(
// CHECK: [[BOUND:%[0-9]+]] = load ptr, ptr @_ZN5Plain9referenceE
// CHECK-NOT: load ptr, ptr [[BOUND]]
// CHECK: ret ptr

// CHECK-LABEL: define ptr @_Z13plainConstant5Plain(
// CHECK: store ptr @object
// CHECK: ret ptr

int* plainConstant(Plain p) { return &p.constant; }
int* plainReference(Plain* p) { return &p->reference; }
int* templateConstant(Template<int> t) { return &t.constant; }
int* templateReference(Template<int> t) { return &t.reference; }
