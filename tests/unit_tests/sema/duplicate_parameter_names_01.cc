// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

// expected-error@+1 {{redefinition of parameter 'x'}}
void definition(int x, int x) {}

// expected-error@+1 {{redefinition of parameter 'y'}}
void declaration(int y, long y);

// expected-error@+1 {{redefinition of parameter 'z'}}
auto closure = [](int z, int z) {};

// expected-error@+1 {{redefinition of parameter 'a'}}
template <class T> void function(T a, T a);

struct Class {
  // expected-error@+1 {{redefinition of parameter 'b'}}
  void member(int b, int b) {}
  // expected-error@+1 {{redefinition of parameter 'c'}}
  Class(int c, int c) {}
};

// expected-error@+1 {{redefinition of parameter '_'}}
void placeholder(int _, int _) {}

void nested(int value, void (*callback)(int value));

template <class... Ts>
int pack(Ts... ts) {
  return sizeof...(ts);
}
int size = pack(1, 2, 3);
