// RUN: %cxx -std=c++26 -O0 -fverify-ir -emit-llvm %s -o - | %filecheck %s

template <class T>
int run(T value, int& target) {
  auto accumulate = [step(value), &out(target), value]() mutable {
    out += ++step + value + 1;
    return out;
  };
  return accumulate() + accumulate();
}

int use(int& target) { return run(-1, target); }

// CHECK-DAG: define{{.*}} i32 @_Z3useRi(
// CHECK-DAG: call{{.*}} i32 @_Z3runIiEiT_Ri(i32 -1,
// CHECK-DAG: define{{.*}} i32 @_ZZ3runIiEiT_RiENUlvE_clEv(
