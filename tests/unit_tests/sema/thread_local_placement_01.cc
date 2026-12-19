// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

// expected-error@+1 {{'thread_local' cannot appear in this declaration}}
thread_local void f();

struct S {
  // expected-error@+1 {{'thread_local' cannot appear in this declaration}}
  thread_local void m();
  // expected-error@+1 {{'thread_local' cannot appear in this declaration}}
  thread_local int n;
  static thread_local int ok;
};

thread_local int v;

struct P {
  int first;
  int second;
};

void g() {
  thread_local int b;
  static thread_local int c;
  // expected-error@+1 {{'thread_local' cannot appear in this declaration}}
  thread_local void h();
  thread_local auto [x, y] = P{};
}
