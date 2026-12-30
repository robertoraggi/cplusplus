// RUN: %cxx -std=c++26 -emit-llvm %s -o - | %filecheck %s --check-prefix=PAREN
// RUN: %cxx -std=c++26 -emit-llvm %s -o - | %filecheck %s --check-prefix=BRACE

struct T {
  int v;
  T(int);
  ~T();
};

struct Agg {
  const T &r;
};

void mark();

void parenthesized() {
  Agg a(T{1});
  mark();
}

void braced() {
  Agg a{T{2}};
  mark();
}

// PAREN-LABEL: define{{.*}}@_Z13parenthesizedv
// PAREN: call {{.*}}@_ZN1TC1Ei
// PAREN-NOT: define
// PAREN: call {{.*}}@_ZN1TD1Ev
// PAREN-NOT: define
// PAREN: call void @_Z4markv()

// BRACE-LABEL: define{{.*}}@_Z6bracedv
// BRACE: call {{.*}}@_ZN1TC1Ei
// BRACE-NOT: define
// BRACE: call void @_Z4markv()
// BRACE-NOT: define
// BRACE: call {{.*}}@_ZN1TD1Ev
