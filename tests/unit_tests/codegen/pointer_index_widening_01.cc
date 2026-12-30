// RUN: %cxx --target=x86_64-unknown-linux-gnu -std=c++26 -emit-llvm %s -o - | %filecheck %s

enum Unsigned : unsigned { kUnsigned };
enum Signed { kNegative = -1 };

int array[4];

auto add(int* p, unsigned i) -> int* { return p + i; }
auto addSwapped(int* p, unsigned i) -> int* { return i + p; }
auto addSigned(int* p, int i) -> int* { return p + i; }
auto addEnum(int* p, Unsigned i) -> int* { return p + i; }
auto addSignedEnum(int* p, Signed i) -> int* { return p + i; }
auto subtract(int* p, unsigned i) -> int* { return p - i; }
auto subtractSigned(int* p, int i) -> int* { return p - i; }
auto subscript(int* p, unsigned i) -> int& { return p[i]; }
auto subscriptArray(unsigned i) -> int& { return array[i]; }
auto subscriptEnum(Unsigned i) -> int& { return array[i]; }
auto compound(int* p, unsigned i) -> int* { return p += i; }

// CHECK-LABEL: define {{.*}} @_Z8compoundPij(
// CHECK: %[[INDEX:.*]] = zext i32 {{.*}} to i64
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i64 %[[INDEX]]

// CHECK-LABEL: define {{.*}} @_Z13subscriptEnum8Unsigned(
// CHECK: %[[INDEX:.*]] = zext i32 {{.*}} to i64
// CHECK: getelementptr inbounds [4 x i32], ptr @array, i32 0, i64 %[[INDEX]]

// CHECK-LABEL: define {{.*}} @_Z14subscriptArrayj(
// CHECK: %[[INDEX:.*]] = zext i32 {{.*}} to i64
// CHECK: getelementptr inbounds [4 x i32], ptr @array, i32 0, i64 %[[INDEX]]

// CHECK-LABEL: define {{.*}} @_Z9subscriptPij(
// CHECK: %[[INDEX:.*]] = zext i32 {{.*}} to i64
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i64 %[[INDEX]]

// CHECK-LABEL: define {{.*}} @_Z14subtractSignedPii(
// CHECK: %[[INDEX:.*]] = sext i32 {{.*}} to i64
// CHECK: %[[OFFSET:.*]] = sub i64 0, %[[INDEX]]
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i64 %[[OFFSET]]

// CHECK-LABEL: define {{.*}} @_Z8subtractPij(
// CHECK: %[[INDEX:.*]] = zext i32 {{.*}} to i64
// CHECK: %[[OFFSET:.*]] = sub i64 0, %[[INDEX]]
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i64 %[[OFFSET]]

// CHECK-LABEL: define {{.*}} @_Z13addSignedEnumPi6Signed(
// CHECK-NOT: zext
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i32

// CHECK-LABEL: define {{.*}} @_Z7addEnumPi8Unsigned(
// CHECK: %[[INDEX:.*]] = zext i32 {{.*}} to i64
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i64 %[[INDEX]]

// CHECK-LABEL: define {{.*}} @_Z9addSignedPii(
// CHECK-NOT: zext
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i32

// CHECK-LABEL: define {{.*}} @_Z10addSwappedPij(
// CHECK: %[[INDEX:.*]] = zext i32 {{.*}} to i64
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i64 %[[INDEX]]

// CHECK-LABEL: define {{.*}} @_Z3addPij(
// CHECK: %[[INDEX:.*]] = zext i32 {{.*}} to i64
// CHECK: getelementptr inbounds i32, ptr {{.*}}, i64 %[[INDEX]]
