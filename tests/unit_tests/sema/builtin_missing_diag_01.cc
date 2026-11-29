// RUN: %cxx -verify -fsyntax-only %s

// expected-error@1 {{unknown builtin function '__builtin_nontemporal_load'}}
int x = __builtin_nontemporal_load();
