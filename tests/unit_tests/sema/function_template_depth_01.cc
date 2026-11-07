// RUN: not %cxx -fsyntax-only %s 2>&1 | %filecheck %s

template <int N>
int step() {
  if constexpr (N < 1025) return step<N + 1>();
  return N;
}

int entry() { return step<0>(); }

// CHECK: recursive template instantiation exceeded maximum depth of 1024 while instantiating 'step'
