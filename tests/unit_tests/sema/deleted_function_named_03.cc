// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

void overloaded(int) = delete;
void overloaded(double);

void (*pointer)(int) = overloaded;
// expected-error@-1 {{use of deleted function 'overloaded'}}
void (*address)(int) = &overloaded;
// expected-error@-1 {{use of deleted function 'overloaded'}}
void (*other)(double) = &overloaded;
