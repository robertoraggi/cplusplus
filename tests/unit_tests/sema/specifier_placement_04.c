// RUN: %cxx -std=c23 -verify -fsyntax-only %s

void f(void) {
  // expected-error@+1 {{'static' cannot appear in this declaration}}
  static void g(void);
  extern void h(void);
  static int counter;
  static _Thread_local int perThread;
}

// expected-error@+1 {{'thread_local' cannot appear in this declaration}}
_Thread_local void k(void);
static void m(void);
