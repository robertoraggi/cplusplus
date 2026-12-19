// RUN: %cxx -std=c++17 -verify -fsyntax-only %s
// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct RecursiveCandidate {
  template <class = void>
  RecursiveCandidate(const RecursiveCandidate&);

  template <class... Ts>
  RecursiveCandidate(Ts..., const RecursiveCandidate&);

  constexpr RecursiveCandidate(int value) : value(value) {}

  int value;
};

constexpr int valueOf(RecursiveCandidate target) { return target.value; }

static_assert(valueOf(42) == 42);

constexpr int initialize() {
  RecursiveCandidate copied = 42;
  RecursiveCandidate nested{{43}};
  return copied.value + nested.value;
}

static_assert(initialize() == 85);

template <class T>
constexpr int initialize(T value) {
  RecursiveCandidate copied = value;
  RecursiveCandidate nested{{value}};
  return valueOf(value) + copied.value + nested.value;
}

static_assert(initialize(short{7}) == 21);

struct Intermediate {
  constexpr Intermediate(int value) : value(value) {}

  int value;
};

struct Target {
  template <class = void>
  constexpr Target(Intermediate intermediate) : value(intermediate.value) {}

  int value;
};

static_assert(Target(42).value == 42);

int select(Target);
bool select(...);

static_assert(__is_same(decltype(select(42)), bool));
static_assert(__is_same(decltype(select(Intermediate{42})), int));

template <class T>
struct Construct {
  static constexpr int valueOf(T value) { return Target(value).value; }

  static constexpr bool selectsFallback(T value) {
    return __is_same(decltype(select(value)), bool);
  }
};

static_assert(Construct<int>::valueOf(42) == 42);
static_assert(Construct<int>::selectsFallback(42));
static_assert(!Construct<Intermediate>::selectsFallback(Intermediate{42}));
