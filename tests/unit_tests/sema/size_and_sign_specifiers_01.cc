// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

struct S {};
typedef int Int;

unsigned int long a1;
long unsigned a2;
int long unsigned const long a3 = 1;
char unsigned a4;
signed char a5;
double long a6;
unsigned _BitInt(4) a7;
_Complex long double a8;
short unsigned int a9;

long auto b1 = 1;         // expected-error {{'long' cannot be combined with 'auto'}}
auto unsigned b2 = 1;     // expected-error {{'unsigned' cannot be combined with 'auto'}}
unsigned double b3;       // expected-error {{'unsigned' cannot be combined with 'double'}}
long long double b4;      // expected-error {{'long' cannot be combined with 'double'}}
short double b5;          // expected-error {{'short' cannot be combined with 'double'}}
long float b6;            // expected-error {{'long' cannot be combined with 'float'}}
short char b7;            // expected-error {{'short' cannot be combined with 'char'}}
long bool b8;             // expected-error {{'long' cannot be combined with 'bool'}}
unsigned wchar_t b9;      // expected-error {{'unsigned' cannot be combined with 'wchar_t'}}
signed char16_t b10;      // expected-error {{'signed' cannot be combined with 'char16_t'}}
Int unsigned b11;         // expected-error {{'unsigned' cannot be combined with 'Int'}}
S long b12;               // expected-error {{'long' cannot be combined with 'S'}}
long void f();            // expected-error {{'long' cannot be combined with 'void'}}

long long long c1;        // expected-error {{duplicate 'long'}}
unsigned unsigned c2;     // expected-error {{duplicate 'unsigned'}}
short short c3;           // expected-error {{duplicate 'short'}}
unsigned signed c4;       // expected-error {{'signed' cannot be combined with 'unsigned'}}
short long c5;            // expected-error {{'long' cannot be combined with 'short'}}

int d1 = sizeof(unsigned float);  // expected-error {{'unsigned' cannot be combined with 'float'}}
using Alias = long bool;  // expected-error {{'long' cannot be combined with 'bool'}}
