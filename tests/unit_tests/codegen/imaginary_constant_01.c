// RUN: %cxx --target=arm64-apple-macosx -emit-llvm %s -o - | %filecheck %s
// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O0 %s -o %t0 && %t0 %}
// RUN: %if native-link %{ %cxx -toolchain %native_toolchain -O2 %s -o %t2 && %t2 %}

// CHECK-DAG: @sum = global %"$complex.double" { double 1.000000e+00, double 2.000000e+00 }, align 8
// CHECK-DAG: @integer = global %"$complex.int" { i32 0, i32 3 }, align 4
// CHECK-DAG: @single = global %"$complex.float" { float 0.000000e+00, float 1.500000e+00 }, align 4
// CHECK-DAG: @extended = global %"$complex.long double" { double 0.000000e+00, double 2.500000e-01 }, align 8
// CHECK-DAG: @wide = global %"$complex.unsigned long" { i64 0, i64 16 }, align 8

double _Complex sum = 1.0 + 2.0i;
_Complex int integer = 3i;
float _Complex single = 1.5fi;
long double _Complex extended = 0x1p-2il;
_Complex unsigned long wide = 0x10uli;

double _Complex rotate(double x) { return x * 1.0i + 1; }

int main(void) {
  double _Complex z = 2.0j * 3;
  _Complex int k = 2i + 1;
  _Complex float f = 1.0if * 2;
  double _Complex r = rotate(4);
  if (__real__ z != 0 || __imag__ z != 6) return 1;
  if (__real__ k != 1 || __imag__ k != 2) return 2;
  if (__real__ f != 0 || __imag__ f != 2) return 3;
  if (__real__ r != 1 || __imag__ r != 4) return 4;
  if (__real__ sum != 1 || __imag__ sum != 2) return 5;
  if (__real__ integer != 0 || __imag__ integer != 3) return 6;
  if (__imag__ extended != 0.25L || __imag__ wide != 16) return 7;
  return 0;
}
