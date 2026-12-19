// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

// expected-error@+1 {{'inline' cannot appear in this declaration}}
void p1(inline int a);
// expected-error@+1 {{'static' cannot appear in this declaration}}
void p2(static int a);
// expected-error@+1 {{'extern' cannot appear in this declaration}}
void p3(extern int a);
// expected-error@+1 {{'thread_local' cannot appear in this declaration}}
void p4(thread_local int a);
// expected-error@+1 {{'typedef' cannot appear in this declaration}}
void p5(typedef int a);
// expected-error@+1 {{'constinit' cannot appear in this declaration}}
void p6(constinit int a);
// expected-error@+1 {{'static' cannot appear in this declaration}}
template <static int N> struct T1 {};
// expected-error@+1 {{'inline' cannot appear in this declaration}}
template <inline int N> struct T2 {};
