// RUN: %cxx -std=c++26 -emit-llvm %s -o - | %filecheck %s

struct Resource {
  Resource();
  Resource(Resource&&);
  ~Resource();
};

template <class T>
void consume(T);

void temporary() {
  consume([resource = Resource()] {});
}

// CHECK-LABEL: define {{.*}}void @_Z9temporaryv(
// CHECK: call {{.*}} @_ZN8ResourceC1Ev(
// CHECK: call void @"_Z7consume
// CHECK: call {{.*}} @"_ZZ9temporaryvEN3$_0D{{[12]}}Ev"(
// CHECK: ret void
