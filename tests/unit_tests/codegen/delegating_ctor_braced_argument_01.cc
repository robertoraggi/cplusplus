// REQUIRES: native-link
// RUN: %cxx -std=c++26 -toolchain %native_toolchain -O2 %s -o %t && %t

#include <initializer_list>

struct Padding {
  int first;
};

struct Base {
  int second;
};

struct Derived : Padding, Base {};

template <class T>
struct Packet {
  enum class Kind { Object };

  struct Argument {
    T value;
    const Base* target;
  };

  T value;
  const Base* target;

  Packet(Kind, Argument argument, T adjustment = 1)
      : value(argument.value + adjustment), target(argument.target) {}

  Packet(T input, Derived* pointer) : Packet(Kind::Object, {input, pointer}) {}
};

struct WithList {
  int value;

  explicit WithList(int) : value(-1) {}
  explicit WithList(std::initializer_list<int> input) : value(*input.begin()) {}
  WithList(short input) : WithList{input} {}
};

int main() {
  volatile short seed = 7;
  Derived object{{1}, {2}};
  Packet<int> first(seed, &object);
  Packet<long> second(seed, &object);
  return (first.value != 8 || first.target != static_cast<Base*>(&object)) +
         (second.value != 8 || second.target != static_cast<Base*>(&object)) +
         (WithList(seed).value != 7);
}
