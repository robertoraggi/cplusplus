// RUN: %cxx -std=c++26 -target wasm32-unknown-unknown -emit-llvm %s -o - | %filecheck %s

struct Source {
  operator long long() const;
};
Source source;
int number();

struct Aggregate {
  int first;
  unsigned char character = {87};
  double real = {87};
  long long wide = {number()};
  long long converted = {source};
};

void use(Aggregate&);

void aggregate() {
  Aggregate object{1};
  use(object);
}

// CHECK-LABEL: define {{.*}}void @_Z9aggregatev()
// CHECK: store i8 87, ptr
// CHECK: store double 8.700000e+01, ptr
// CHECK: %[[NUMBER:[0-9]+]] = call i32 @_Z6numberv()
// CHECK: %[[WIDE:[0-9]+]] = sext i32 %[[NUMBER]] to i64
// CHECK: store i64 %[[WIDE]], ptr
// CHECK: %[[CONVERTED:[0-9]+]] = call i64 @_ZNK6SourcecvxEv(ptr @source)
// CHECK: store i64 %[[CONVERTED]], ptr
