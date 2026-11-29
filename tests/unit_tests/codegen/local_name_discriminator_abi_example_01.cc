// RUN: %cxx -toolchain macos -emit-llvm %s -o - | %filecheck %s

inline void g(int) {
  { struct S {}; }
  { struct S {}; }
  { struct S {}; }
  struct S {
    void f(int) {
      struct {} x1;
      struct {} x2;
      struct {
        int fx() { return 3; }
      } x3;
      x3.fx();
    }
  } s;
  s.f(1);
}

void use() { g(0); }

// CHECK-DAG: define linkonce_odr void @_ZZ1giEN1S1fE_2i(
// CHECK-DAG: define linkonce_odr i32 @_ZZZ1giEN1S1fE_2iENUt1_2fxEv(
