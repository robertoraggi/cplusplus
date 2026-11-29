// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

#include <initializer_list>

struct Ref {
  double* p;
  constexpr Ref(double& value) : p(&value) {}
};

struct Pair {
  Ref a;
  Ref b;
  constexpr Pair(Ref first, Ref second) : a(first), b(second) {}
};

struct DeviceVector {
  constexpr DeviceVector(double, double) {}
};

constexpr double sum(Pair value) { return *value.a.p + *value.b.p; }
constexpr double sum(DeviceVector&) { return -1; }

template <class T>
struct Communicator {};

template <class T>
constexpr double sum(Pair value, Communicator<T>) {
  return *value.a.p + *value.b.p;
}

template <class T>
constexpr double sum(DeviceVector&, Communicator<T>) {
  return -1;
}

constexpr bool selectsValue() {
  double a = 2;
  double b = 3;
  DeviceVector vector(a, b);
  return sum({a, b}) == 5 && sum<double>({a, b}, Communicator<double>{}) == 5 &&
         sum({vector}) == -1;
}

static_assert(selectsValue());

constexpr void set(int (&array)[2]) { array[1] = 7; }

constexpr bool bindsArray() {
  int array[2] = {};
  auto function = &set;
  function({array});
  return array[1] == 7;
}

static_assert(bindsArray());

constexpr int select(const std::initializer_list<int>&) { return 1; }
constexpr int select(std::initializer_list<int>&&) { return 2; }
static_assert(select({1, 2}) == 2);

struct Aggregate {
  int value;
};

constexpr int select(Aggregate&& argument) { return argument.value; }
static_assert(select({.value = 9}) == 9);

struct Ambiguous {
  Ambiguous(short);
  Ambiguous(unsigned short);
};

void prefer(Ambiguous);
constexpr int prefer(int value) { return value; }
static_assert(prefer({3}) == 3);
