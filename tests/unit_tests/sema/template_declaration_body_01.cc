// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct C {
  // expected-error@+1 {{'concept' cannot appear in this declaration}}
  template <class T> concept K = true;
};

// expected-error@+1 {{'typedef' cannot appear in this declaration}}
template <class T> typedef int TD;

template <class T> concept Any = true;
template <class T> using Alias = T;
