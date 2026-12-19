// REQUIRES: native-link
// RUN: %cxx -std=c++26 -toolchain %native_toolchain -O2 %s -o %t && %t

int constructed;
int destroyed;

struct Snapshot {
  int value;

  explicit Snapshot(int seed) : value(seed) { ++constructed; }
  Snapshot(const Snapshot&) = delete;
  ~Snapshot() { ++destroyed; }
};

Snapshot makeSnapshot(int value) { return Snapshot(value); }

template <class T>
int read(T seed) {
  auto readParen = [snapshot(makeSnapshot(seed))] { return snapshot.value; };
  auto readEqual = [snapshot = makeSnapshot(seed + 1)] { return snapshot.value; };
  return readParen() + readEqual();
}

int main() {
  volatile int seed = 17;
  auto first = read(static_cast<int>(seed));
  auto second = read(static_cast<long>(seed));
  return (first != 35) + (second != 35) + (constructed != 4) + (destroyed != 4);
}
