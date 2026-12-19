// RUN: %cxx -verify -fsyntax-only %s

int (*const p1)(char) = 0;
int (*volatile* p2)(char);
int* (*const* p3)(char);
int (*const p4)[3] = 0;
const int* const* const p5 = 0;

// expected-error@+1 {{cannot initialize type 'int' with expression of type 'int (* const)(char)'}}
int x1 = p1;

// expected-error@+1 {{cannot initialize type 'int' with expression of type 'int (* volatile*)(char)'}}
int x2 = p2;

// expected-error@+1 {{cannot initialize type 'int' with expression of type 'int* (* const*)(char)'}}
int x3 = p3;

// expected-error@+1 {{cannot initialize type 'int' with expression of type 'int (* const)[3]'}}
int x4 = p4;

// expected-error@+1 {{cannot initialize type 'int' with expression of type 'const int* const* const'}}
int x5 = p5;
