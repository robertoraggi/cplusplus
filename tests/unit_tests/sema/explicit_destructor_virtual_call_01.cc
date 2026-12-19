// RUN: %cxx -std=c++20 -verify -fsyntax-only %s
// expected-no-diagnostics

struct Base {
  int* trace;
  constexpr Base(int* trace) : trace(trace) {}
  constexpr virtual ~Base() { *trace = *trace * 10 + 1; }
};

struct Derived : Base {
  constexpr Derived(int* trace) : Base(trace) {}
  constexpr ~Derived() { *trace = *trace * 10 + 2; }
};

union Storage {
  Derived object;
  constexpr Storage(int* trace) : object(trace) {}
  constexpr ~Storage() {}
};

constexpr int destroyThroughBase() {
  int trace = 0;
  Storage storage(&trace);
  Base* base = &storage.object;
  base->~Base();
  return trace;
}

static_assert(destroyThroughBase() == 21);
