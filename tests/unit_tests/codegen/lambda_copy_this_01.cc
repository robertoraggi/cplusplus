// RUN: %cxx -std=c++26 -O0 -fverify-ir -emit-llvm %s -o - | %filecheck %s

struct Snapshot {
  int value;

  Snapshot(const Snapshot&);

  auto copy() { return [*this] { return value; }; }
};

int read(Snapshot& source) { return source.copy()(); }

// CHECK-DAG: call {{.*}} @_ZN8SnapshotC1ERKS_(ptr {{.*}}, ptr {{.*}})
// CHECK-DAG: define {{.*}} i32 @_ZZN8Snapshot4copyEvENKUlvE_clEv(
