// RUN: %cxx -verify -fsyntax-only -xc %s
// expected-no-diagnostics

struct A {
  int x;
};

void f(void) {
  struct A* p = (struct A*)0;
  unsigned long n = sizeof(struct A);
  (void)p;
  (void)n;
  struct A;
  struct A* q = 0;
  (void)q;
}
