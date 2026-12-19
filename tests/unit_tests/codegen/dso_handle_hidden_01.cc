// RUN: %cxx --target=arm64-apple-macosx -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %cxx --target=wasm32-wasip1 -std=c++26 -emit-llvm -S %s -o - | %filecheck %s
// RUN: %if llvm-clang %{ %llvm_clang --target=arm64-apple-macosx -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=x86_64-linux-gnu -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}
// RUN: %if llvm-clang %{ %llvm_clang --target=wasm32-wasip1 -fvisibility=default -std=c++26 -S -emit-llvm %s -o - | %filecheck %s %}

// CHECK: @__dso_handle = external hidden global i8
// CHECK: call i32 @__cxa_atexit({{.*}}ptr @__dso_handle)

struct Resource {
  ~Resource();
};

Resource resource;
