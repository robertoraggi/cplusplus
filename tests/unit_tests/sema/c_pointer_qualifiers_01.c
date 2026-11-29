// RUN: %cxx -verify -fsyntax-only %s

void consume(int *);

void initialize(const int *ci, const volatile char *cvc, int *i) {
  // expected-warning@+1 {{converting 'const int*' to 'int*' discards qualifiers of the pointed-to type}}
  int *a = ci;
  // expected-warning@+1 {{converting 'const volatile char*' to 'void*' discards qualifiers of the pointed-to type}}
  void *b = cvc;
  const int *c = i;
  int *d = (int *)ci;
  (void)a;
  (void)b;
  (void)c;
  (void)d;
}

void pass(const int *ci) {
  // expected-warning@+1 {{converting 'const int*' to 'int*' discards qualifiers of the pointed-to type}}
  consume(ci);
}

int *give(const int *ci) {
  // expected-warning@+1 {{converting 'const int*' to 'int*' discards qualifiers of the pointed-to type}}
  return ci;
}
