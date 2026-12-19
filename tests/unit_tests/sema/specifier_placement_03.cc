// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

// expected-error@+1 {{function parameters cannot be declared constexpr}}
void q1(constexpr int);
// expected-error@+1 {{consteval can only be applied to a function or function template}}
void q2(consteval int);
// expected-error@+1 {{'static' cannot appear in this declaration}}
void q3(static int);
// expected-error@+1 {{'inline' cannot appear in this declaration}}
void q4(inline int);
// expected-error@+1 {{'virtual' can be used only in a function declaration}}
void q5(virtual int);
// expected-error@+1 {{'mutable' cannot appear in this declaration}}
void q6(mutable int);
// expected-error@+1 {{'constinit' cannot appear in this declaration}}
void q7(constinit int);
