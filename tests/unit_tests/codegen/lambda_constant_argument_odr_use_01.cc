// RUN: %cxx -std=c++20 --target=x86_64-linux-gnu -emit-llvm -O0 %s -o - | %filecheck %s

template <unsigned N>
struct Buffer {
  int values[N];
};

int sink(int, int);

// CHECK-DAG: %"{{.*}}anon{{.*}}" = type { i32 }
// CHECK-DAG: %"6BufferILj2EE" = type { [2 x i32] }
// CHECK: call{{.*}} @_Z4sinkii
int read(int input) {
  constexpr int extent = 2;
  auto call = [=] {
    Buffer<extent> buffer{{input, 3}};
    int values[extent]{5, 7};
    return sink(buffer.values[0], values[1]);
  };
  static_assert(sizeof(call) == sizeof(input));
  return call();
}
