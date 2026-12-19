// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

int f(int);  // expected-note {{previous declaration is here}}
long f(int);  // expected-error {{conflicting declaration of 'f'}}
