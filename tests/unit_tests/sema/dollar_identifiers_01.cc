// RUN: %cxx -verify -fcheck %s
// expected-no-diagnostics

#define MAKE$NAME(a, b) a##$##b

constexpr int MAKE$NAME(my, var) = 10;

constexpr auto $lead() -> int { return 5; }

constexpr auto a$b(int x) -> int { return x + $lead() + my$var; }

static_assert(a$b(2) == 17);
