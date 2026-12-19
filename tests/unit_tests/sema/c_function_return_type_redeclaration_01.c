// RUN: %cxx -verify -fsyntax-only %s

int f1(void);
const int f1(void);

_Atomic int f2(void);
int f2(void);

int f3();       // expected-note {{previous declaration of 'f3' is here}}
long f3(void);  // expected-error {{conflicting types for 'f3'}}

const int f4(void) { return 4; }
int (*p4)(void) = f4;
