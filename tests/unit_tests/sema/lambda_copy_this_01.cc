// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// RUN: %cxx -std=c++17 -verify -fsyntax-only %s
// expected-no-diagnostics

template <class T>
struct Snapshot {
  T value;

  constexpr Snapshot(T value) : value(value) {}
  constexpr Snapshot(const Snapshot& source) : value(source.value + 1) {}

  constexpr auto read() const {
    return [*this] {
      static_assert(__is_same(decltype(this), const Snapshot*));
      return this->value;
    };
  }

  constexpr auto increment() {
    return [*this]() mutable {
      static_assert(__is_same(decltype(this), Snapshot*));
      return ++value;
    };
  }

  constexpr auto nested() {
    return [*this]() mutable {
      auto read = [*this] { return value; };
      auto increment = [this] { return ++value; };
      return read() + increment();
    };
  }
};

constexpr bool check() {
  Snapshot<int> source(5);
  auto read = source.read();
  auto increment = source.increment();
  auto nested = source.nested();
  source.value = 90;
  return read() == 6 && increment() == 7 && increment() == 8 &&
         nested() == 14 && nested() == 16 &&
         source.value == 90;
}

static_assert(check());
