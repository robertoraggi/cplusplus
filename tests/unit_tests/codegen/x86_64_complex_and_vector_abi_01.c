// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s

typedef float v4f __attribute__((vector_size(16)));
typedef int v4i __attribute__((vector_size(16)));
typedef float v2f __attribute__((vector_size(8)));

struct V {
  v4f v;
};
struct X {
  v4i v;
};
struct W {
  v2f v;
};
struct Y {
  v2f a;
  double b;
};
struct Q {
  __float128 a;
};
union U {
  v4f v;
  long l;
};
struct L {
  long double a;
};

// CHECK-DAG: define {{.*}}{ x86_fp80, x86_fp80 } @complex_long_double(ptr byval(%"$complex.long double") align 16 %0)
_Complex long double complex_long_double(_Complex long double x) { return x; }

// CHECK-DAG: define {{.*}}<4 x float> @vector_struct(<4 x float> %0)
struct V vector_struct(struct V x) { return x; }

// CHECK-DAG: define {{.*}}<4 x i32> @integer_vector_struct(<4 x i32> %0)
struct X integer_vector_struct(struct X x) { return x; }

// CHECK-DAG: define {{.*}}double @small_vector_struct(double %0)
struct W small_vector_struct(struct W x) { return x; }

// CHECK-DAG: define {{.*}}{ double, double } @mixed_vector_struct(double %0, double %1)
struct Y mixed_vector_struct(struct Y x) { return x; }

// CHECK-DAG: define {{.*}}fp128 @float128_struct(fp128 %0)
struct Q float128_struct(struct Q x) { return x; }

// CHECK-DAG: define {{.*}}{ i64, double } @vector_integer_union(i64 %0, double %1)
union U vector_integer_union(union U x) { return x; }

// CHECK-DAG: define {{.*}}x86_fp80 @long_double_struct(ptr byval(%L) align 16 %0)
struct L long_double_struct(struct L x) { return x; }
