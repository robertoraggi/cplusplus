// RUN: %cxx -std=c++26 -fverify-ir -emit-llvm %s -o - | %filecheck %s

namespace platform {
struct Result {
  int value;
};

struct Triple {
  Triple(Result);
  bool valid() const;
};

namespace sys {
Result getTriple();
}
}

bool check() {
  if (platform::Triple(platform::sys::getTriple()).valid()) return true;
  return false;
}

// CHECK-NOT: @_ZN8platform3sys9getTripleE =
// CHECK: call {{.*}} @_ZN8platform3sys9getTripleEv()
