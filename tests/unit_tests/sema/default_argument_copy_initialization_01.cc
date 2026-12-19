// RUN: %cxx -verify -fsyntax-only %s

void g(int* p = 1.0);  // expected-error {{cannot initialize type 'int*' with expression of type 'double'}}
void h(int& r = 1);  // expected-error {{invalid initialization of reference of type 'int&' from expression of type 'int'}}

template <class T>
void t(T* p = 1.0);  // expected-error {{cannot initialize type 'int*' with expression of type 'double'}}

template <class T>
void v(T x = 1);

void unused(long* p = 2.0);  // expected-error {{cannot initialize type 'long*' with expression of type 'double'}}

void use() {
  g();
  h();
  t<int>();
  v<int>();
}
