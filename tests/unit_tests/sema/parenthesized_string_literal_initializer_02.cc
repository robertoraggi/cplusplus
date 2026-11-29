// RUN: %cxx -verify -fsyntax-only %s

char t1[2] = ("abc"); // expected-error {{initializer-string for char array is too long}}
char t2[2]("abc"); // expected-error {{initializer-string for char array is too long}}
char t3[2] = {("abc")}; // expected-error {{initializer-string for char array is too long}}
char x1[] = (L"ab"); // expected-error {{cannot initialize an array of 'char' with a string literal of element type 'wchar_t'}}
char x2[]{(L"ab")}; // expected-error {{cannot initialize an array of 'char' with a string literal of element type 'wchar_t'}}
int i1[] = ("ab"); // expected-error {{array initializer must be an initializer list}}
int i2[3] = {("ab")}; // expected-error {{cannot initialize array element of type 'int' with expression of type 'const char [3]'}}
wchar_t w1[] = ("ab"); // expected-error {{cannot initialize an array of 'wchar_t' with a string literal of element type 'char'}}

struct S {
  char m[2];
};

S s1{("abc")}; // expected-error {{initializer-string for char array is too long}}

struct N {
  char m[2] = ("abc"); // expected-error {{initializer-string for char array is too long}}
};

char c1[3] = ("abc"[0] ? "ab" : "cd"); // expected-error {{array initializer must be an initializer list}}
