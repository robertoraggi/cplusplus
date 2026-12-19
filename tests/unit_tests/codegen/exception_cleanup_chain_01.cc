// RUN: %cxx --target=aarch64-linux-gnu -fexceptions -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -fexceptions -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=arm64-apple-macosx -fexceptions -emit-llvm %s -o - | %filecheck %s

struct S {
  S(int);
  ~S();
};

void f();

void g() {
  S a(1);
  f();
  S b(2);
  f();
  f();
}

// CHECK-LABEL: define {{.*}}void @_Z1gv()
// CHECK: %[[A:[0-9]+]] = alloca %S
// CHECK: %[[B:[0-9]+]] = alloca %S
// CHECK: invoke void @_Z1fv()
// CHECK-NEXT: to label %{{[0-9]+}} unwind label %[[OUTER:[0-9]+]]
// CHECK: invoke {{void|ptr}} @_ZN1SC1Ei(ptr %[[B]], i32 2)
// CHECK-NEXT: to label %{{[0-9]+}} unwind label %[[OUTER]]
// CHECK: {{^}}[[DESTROY_A:[0-9]+]]:{{.*}}preds = {{.*}}%[[OUTER]]{{(,|$)}}
// CHECK-NEXT: call {{void|ptr}} @_ZN1SD1Ev(ptr %[[A]])
// CHECK: {{^}}[[OUTER]]:
// CHECK-NEXT: landingpad
// CHECK-NEXT: cleanup
// CHECK: br label %[[DESTROY_A]]
// CHECK: invoke void @_Z1fv()
// CHECK-NEXT: to label %{{[0-9]+}} unwind label %[[INNER:[0-9]+]]
// CHECK: invoke void @_Z1fv()
// CHECK-NEXT: to label %{{[0-9]+}} unwind label %[[INNER]]
// CHECK: {{^}}[[DESTROY_B:[0-9]+]]:{{.*}}preds = {{.*}}%[[INNER]]{{(,|$)}}
// CHECK-NEXT: call {{void|ptr}} @_ZN1SD1Ev(ptr %[[B]])
// CHECK-NEXT: br label %[[DESTROY_A]]
// CHECK: {{^}}[[INNER]]:
// CHECK-NEXT: landingpad
// CHECK-NEXT: cleanup
// CHECK: br label %[[DESTROY_B]]
// CHECK-NOT: landingpad
// CHECK: {{^}}}
