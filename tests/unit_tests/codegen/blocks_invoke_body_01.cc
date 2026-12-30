// RUN: %cxx --target=arm64-apple-macosx -std=c++17 -emit-llvm -S %s -o %t.cxx.ll
// RUN: %filecheck %s --check-prefix=FALLS < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=DESTROYS < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=NOTHROW < %t.cxx.ll
// RUN: %filecheck %s --check-prefix=RETURNS < %t.cxx.ll
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -fblocks -std=c++17 -S -emit-llvm %s -o %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=FALLS < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=DESTROYS < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=NOTHROW < %t.clang.ll %}
// RUN: %if llvm-clang %{ %filecheck %s --check-prefix=RETURNS < %t.clang.ll %}

struct D {
  ~D();
};

void g();

void (^falls)() = ^{ g(); };

// FALLS-LABEL: define internal void @falls_block_invoke(
// FALLS: call void @_Z1gv()
// FALLS: ret void
// FALLS-NEXT: }

void (^destroys)() = ^{
  D d;
  g();
};

// DESTROYS-LABEL: define internal void @destroys_block_invoke_2(
// DESTROYS-SAME: personality ptr @__gxx_personality_v0
// DESTROYS-DAG: invoke void @_Z1gv()
// DESTROYS-DAG: landingpad { ptr, i32 }
// DESTROYS-DAG: resume { ptr, i32 }
// DESTROYS-DAG: call {{.*}}ptr @_ZN1DD1Ev(
// DESTROYS-DAG: call {{.*}}ptr @_ZN1DD1Ev(
// DESTROYS-LABEL: {{^}}}

void (^nothrow)() = ^() noexcept {
  D d;
  g();
};

// NOTHROW-LABEL: define internal void @nothrow_block_invoke_3(
// NOTHROW-NOT: @_ZSt9terminatev
// NOTHROW-DAG: invoke void @_Z1gv()
// NOTHROW-DAG: landingpad { ptr, i32 }
// NOTHROW-DAG: resume { ptr, i32 }
// NOTHROW-NOT: @_ZSt9terminatev
// NOTHROW-LABEL: {{^}}}

int (^returns)(int) = ^(int x) {
  if (x) return x;
  return 0;
};

// RETURNS-LABEL: define internal {{(noundef )?}}i32 @returns_block_invoke_4(ptr {{(noundef )?}}%0, i32 {{(noundef )?}}%1)
// RETURNS-DAG: store i32 0, ptr [[RESULT:%[0-9]+]]
// RETURNS-DAG: [[VALUE:%[0-9]+]] = load i32, ptr [[RESULT]]
// RETURNS-DAG: ret i32 [[VALUE]]
// RETURNS-LABEL: {{^}}}
