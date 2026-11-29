// RUN: %cxx -toolchain wasm32 -std=c11 -emit-llvm -o - %s | %filecheck %s

extern int close$NOCANCEL(int fd);

int call_close(int fd) { return close$NOCANCEL(fd); }

// CHECK-LABEL: define i32 @call_close(i32 %0)
// CHECK: call i32 @"close$NOCANCEL"(i32 %{{.*}})
