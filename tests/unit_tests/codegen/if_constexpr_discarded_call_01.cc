// RUN: %cxx --target=x86_64-linux-gnu -emit-llvm %s -o - | %filecheck %s

template <class T> int bad() { return T::nope; }

int f() {
  if constexpr (false) {
    return bad<int>();
  }
  return 1;
}

// CHECK-LABEL: define dso_local i32 @_Z1fv()
// CHECK-NOT: _Z3badIiEiv
// CHECK: store i32 1, ptr
// CHECK-NOT: _Z3badIiEiv
// CHECK: {{^}}}
