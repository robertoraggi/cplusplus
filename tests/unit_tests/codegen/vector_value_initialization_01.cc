// RUN: %cxx --target=x86_64-linux-gnu -std=c++26 -O2 -emit-llvm %s -o - | %filecheck %s
// RUN: %cxx --target=aarch64-linux-gnu -std=c++26 -O2 -emit-llvm %s -o - | %filecheck %s

using Integers = int __attribute__((vector_size(16)));
using Floats = float __attribute__((vector_size(16)));

template <class Vector>
struct Holder {
  Vector value;
  Holder() : value{Vector()} {}
};

extern "C" Integers integers() { return Holder<Integers>().value; }
extern "C" Floats floats() { return Holder<Floats>().value; }

// CHECK-DAG: define {{.*}}<4 x i32> @integers()
// CHECK-DAG: ret <4 x i32> zeroinitializer
// CHECK-DAG: define {{.*}}<4 x float> @floats()
// CHECK-DAG: ret <4 x float> zeroinitializer
