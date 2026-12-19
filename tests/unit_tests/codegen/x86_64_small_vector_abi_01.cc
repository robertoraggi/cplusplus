// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,SYSV
// RUN: %cxx --target=x86_64-apple-macosx -std=c++26 -emit-llvm %s -o - | %filecheck %s --check-prefixes=CHECK,DARWIN

using Bytes = char __attribute__((vector_size(4)));
using FloatVec = float __attribute__((vector_size(4)));
using DoubleVec = double __attribute__((vector_size(8)));
using IntPair = int __attribute__((vector_size(8)));
using LongVec = long long __attribute__((vector_size(8)));
using IntQuad = int __attribute__((vector_size(16)));

template <class V>
V identity(V value) {
  return value;
}

struct DoubleRecord {
  DoubleVec value;
};

struct LongRecord {
  LongVec value;
};

extern "C" Bytes bytes(Bytes value) { return identity(value); }
extern "C" FloatVec float_vector(FloatVec value) { return identity(value); }
extern "C" DoubleVec double_vector(DoubleVec value) { return identity(value); }
extern "C" IntPair int_pair(IntPair value) { return identity(value); }
extern "C" LongVec long_vector(LongVec value) { return identity(value); }
extern "C" IntQuad int_quad(IntQuad value) { return identity(value); }

extern "C" DoubleRecord double_record(DoubleRecord value) { return value; }
extern "C" LongRecord long_record(LongRecord value) { return value; }

extern "C" LongVec spilled(double, double, double, double, double, double,
                           double, double, LongVec value) {
  return value;
}

// CHECK-DAG: define {{.*}}i32 @bytes(i32 %0)
// CHECK-DAG: define {{.*}}i32 @float_vector(i32 %0)
// CHECK-DAG: define {{.*}}<1 x double> @double_vector(ptr byval(<1 x double>) align 8 %0)
// CHECK-DAG: define {{.*}}double @int_pair(double %0)
// CHECK-DAG: define {{.*}}<4 x i32> @int_quad(<4 x i32> %0)
// CHECK-DAG: define {{.*}}void @double_record(ptr sret(%DoubleRecord) align 8 %0, ptr byval(%DoubleRecord) align 8 %1)
// SYSV-DAG: define {{.*}}double @long_vector(double %0)
// SYSV-DAG: define {{.*}}double @long_record(double %0)
// SYSV-DAG: define {{.*}}double @spilled({{.*}}ptr byval(<1 x i64>) align 8 %8)
// DARWIN-DAG: define i64 @long_vector(i64 %0)
// DARWIN-DAG: define i64 @long_record(i64 %0)
// DARWIN-DAG: define i64 @spilled({{.*}}, i64 %8)
