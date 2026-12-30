// RUN: %cxx --target=arm64-apple-macosx -std=c23 -emit-llvm -S -o - %s | %filecheck %s

typedef _Complex double Z;

Z multiply(Z a, Z b) { return a * b; }
Z divide(Z a, Z b) { return a / b; }
Z multiplyByReal(Z a, double b) { return a * b; }
Z divideByReal(Z a, double b) { return a / b; }
Z divideReal(double a, Z b) { return a / b; }
Z addReal(Z a, double b) { return a + b; }
Z subtractFromReal(double a, Z b) { return a - b; }
Z choose(int c, Z a, double b) { return c ? a : b; }

// CHECK-LABEL: @choose(
// CHECK: insertvalue {{.*}}, double 0.0{{.*}}, 1

// CHECK-LABEL: @subtractFromReal(
// CHECK: fneg double
// CHECK: fsub double
// CHECK-NOT: fsub double

// CHECK-LABEL: @addReal(
// CHECK: fadd double
// CHECK-NOT: fadd double

// CHECK-LABEL: @divideReal(
// CHECK: call {{.*}} @__divdc3(double {{%[0-9]+}}, double 0.0

// CHECK-LABEL: @divideByReal(
// CHECK: fdiv double
// CHECK: fdiv double
// CHECK-NOT: call

// CHECK-LABEL: @multiplyByReal(
// CHECK: fmul double
// CHECK: fmul double
// CHECK-NOT: call

// CHECK-LABEL: @divide(
// CHECK: call {{.*}} @__divdc3(

// CHECK-LABEL: @multiply(
// CHECK: [[REAL:%[0-9]+]] = fsub double
// CHECK: [[IMAG:%[0-9]+]] = fadd double
// CHECK-DAG: fcmp une double [[REAL]], [[REAL]]
// CHECK-DAG: fcmp une double [[IMAG]], [[IMAG]]
// CHECK-DAG: call {{.*}} @__muldc3(
