// RUN: %cxx --target=arm64-apple-macosx -std=c23 -emit-llvm -S -o - %s | %filecheck %s

_Atomic(int) counter;
_Atomic(float) ratio;
_Atomic(_Bool) flag;
_Atomic(int*) cursor;
_Atomic(_BitInt(7)) small;

int add(long amount) { return counter += amount; }
void multiply(int factor) { counter *= factor; }
void scale(double factor) { counter += factor; }
float next(void) { return ++ratio; }
_Bool toggle(void) { return flag--; }
int* advance(int count) { return cursor += count; }
int load(void) { return small; }

// CHECK-LABEL: define i32 @load()
// CHECK: [[WIDE:%[0-9]+]] = load atomic i8, ptr @small seq_cst
// CHECK: trunc i8 [[WIDE]] to i7

// CHECK-LABEL: define ptr @advance(i32 %0)
// CHECK: atomicrmw add ptr @cursor, i64 {{.*}} seq_cst

// CHECK-LABEL: define zeroext i1 @toggle()
// CHECK: load atomic i8, ptr @flag seq_cst
// CHECK: cmpxchg ptr @flag, i8

// CHECK-LABEL: define float @next()
// CHECK: [[OLD:%[0-9]+]] = atomicrmw fadd ptr @ratio, float 1.0{{.*}} seq_cst
// CHECK: fadd float [[OLD]], 1.0

// CHECK-LABEL: define void @scale(double %0)
// CHECK: sitofp i32 {{.*}} to double
// CHECK: fadd double
// CHECK: fptosi double {{.*}} to i32
// CHECK: cmpxchg ptr @counter, i32

// CHECK-LABEL: define void @multiply(i32 %0)
// CHECK: load atomic i32, ptr @counter seq_cst
// CHECK: mul nsw i32
// CHECK: cmpxchg ptr @counter, i32

// CHECK-LABEL: define i32 @add(i64 %0)
// CHECK: [[AMOUNT:%[0-9]+]] = trunc i64 {{.*}} to i32
// CHECK: atomicrmw add ptr @counter, i32 [[AMOUNT]] seq_cst
