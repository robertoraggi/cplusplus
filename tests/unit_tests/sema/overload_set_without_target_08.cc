// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

consteval int f(int) { return 1; }
template <class T>
int f(T);

void outside() {
  (void)&f;
  // expected-error@-1 {{immediate-escalating expression must appear in an immediate-escalating function}}
}

consteval void inside() { (void)&f; }

template <class T>
constexpr void escalating() {
  (void)&f;
}

void instantiates() { escalating<int>(); }
