// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

// expected-error@+1 {{a declaration directly contained in a linkage-specification cannot have the storage-class-specifier 'extern'}}
extern "C" extern int a;

// expected-error@+1 {{a declaration directly contained in a linkage-specification cannot have the storage-class-specifier 'static'}}
extern "C" static void g();

// expected-error@+1 {{a declaration directly contained in a linkage-specification cannot have the storage-class-specifier 'thread_local'}}
extern "C" thread_local int t;

// expected-error@+1 {{a declaration directly contained in a linkage-specification cannot have the storage-class-specifier 'static'}}
extern "C++" static int v;

extern "C" {
static int w;
extern int k;
thread_local int u;
}

struct A {
  static void f();
  static int s;
};

extern "C++" void A::f() {}
extern "C++" int A::s = 1;
