// RUN: %cxx -target x86_64-linux-gnu -std=c++26 -emit-llvm -S %s -o %t.cxx.ll
// RUN: %filecheck %s --check-prefix=ORDER < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=BASE < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=PARAM < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=VARIADIC < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=BRACED < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=IGNORED < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=COPY < %t.cxx.ll
// RUN: %if llvm-clang %{ %llvm_clang -target x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=ORDER < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=BASE < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=PARAM < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=VARIADIC < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=BRACED < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=IGNORED < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=COPY < %t.clang.ll %}

int f(int);

struct V1 {
  V1(int = 0);
};
struct V2 {
  V2(int = 0);
};
struct V3 {
  V3();
};
struct L {
  L(int);
};
struct M : virtual V1, virtual V3 {
  M();
};
struct N : virtual V2 {
  N();
};
struct D : M, N, virtual V3 {
  L l;
  D();
};

D::D() : V2(22), V1(11), l(9) {}

// ORDER-LABEL: define {{.*}}void @_ZN1DC1Ev(
// ORDER-NOT: @_ZN1DC2Ev
// ORDER: call void @_ZN2V1C2Ei(ptr {{.*}}, i32 {{.*}}11)
// ORDER: call void @_ZN2V3C2Ev(
// ORDER: call void @_ZN2V2C2Ei(ptr {{.*}}, i32 {{.*}}22)
// ORDER: call void @_ZN1MC2Ev(ptr {{.*}}, ptr {{.*}}@_ZTT1D, {{(i64 8|i64 0, i64 1)}}))
// ORDER: call void @_ZN1NC2Ev(ptr {{.*}}, ptr {{.*}}@_ZTT1D, {{(i64 16|i64 0, i64 2)}}))
// ORDER: call void @_ZN1LC1Ei(ptr {{.*}}, i32 {{.*}}9)
// ORDER-NOT: @_ZN1DC2Ev
// ORDER: {{^}}}

// BASE-LABEL: define {{.*}}void @_ZN1DC2Ev(
// BASE-NOT: @_ZN2V{{[123]}}C
// BASE: call void @_ZN1MC2Ev(
// BASE-NOT: @_ZN2V{{[123]}}C
// BASE: {{^}}}

struct P {
  int* p;
  P(int&);
};
struct Q : virtual P {
  Q(int);
};

Q::Q(int count) : P(count) {}

// PARAM-LABEL: define {{.*}}void @_ZN1QC1Ei(
// PARAM-NOT: @_ZN1QC2Ei
// PARAM: call void @_ZN1PC2ERi(
// PARAM-NOT: @_ZN1QC2Ei
// PARAM: {{^}}}

struct Va {
  Va();
};
struct Vb : virtual Va {
  int sum;
  Vb(int, ...);
};

Vb::Vb(int n, ...) {
  __builtin_va_list list;
  __builtin_va_start(list, n);
  sum = __builtin_va_arg(list, int);
  __builtin_va_end(list);
}

// VARIADIC-LABEL: define {{.*}}void @_ZN2VbC1Eiz(ptr {{.*}}, i32 {{.*}}, ...)
// VARIADIC-NOT: @_ZN2VbC2Eiz
// VARIADIC: call void @_ZN2VaC2Ev(
// VARIADIC: call void @llvm.va_start
// VARIADIC: {{^}}}

struct Agg {
  int a, b;
};
struct Br : virtual Agg {
  Br();
};

Br::Br() : Agg{3, 4} {}

// BRACED-LABEL: define {{.*}}void @_ZN2BrC1Ev(
// BRACED: store i32 3,
// BRACED: store i32 4,
// BRACED: {{^}}}

struct Iv {
  Iv(int);
};
struct Ia : virtual Iv {
  Ia();
  virtual void g() = 0;
};
struct Ic : Ia {
  Ic();
  void g() override;
};

Ia::Ia() : Iv(f(1)) {}
Ic::Ic() : Iv(f(3)) {}

// IGNORED-LABEL: define {{.*}}void @_ZN2IcC2Ev(
// IGNORED-NOT: @_Z1fi
// IGNORED: call void @_ZN2IaC2Ev(
// IGNORED-NOT: @_Z1fi
// IGNORED: {{^}}}

struct Cv {
  Cv(int);
  Cv(const Cv&);
};
struct Ca : virtual Cv {
  Ca();
};
struct Cd : Ca {
  Cd();
};

auto copy(const Cd& d) -> Cd { return d; }

// COPY-LABEL: define {{.*}}void @_ZN2CdC1ERKS_(
// COPY: call void @_ZN2CvC2ERKS_(
// COPY: call void @_ZN2CaC2ERKS_(ptr {{.*}}, ptr {{.*}}@_ZTT2Cd, {{(i64 8|i64 0, i64 1)}}), ptr
// COPY: {{^}}}
