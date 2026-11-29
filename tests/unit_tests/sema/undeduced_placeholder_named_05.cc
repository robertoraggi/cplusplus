// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

auto factorial(int n) {
  if (n == 0) return 1;
  return n * factorial(n - 1);
}

auto later();

auto later() { return 1; }

int use() { return factorial(3) + later(); }

// expected-no-diagnostics
