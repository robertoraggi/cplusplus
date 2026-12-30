// RUN: %cxx -std=c++26 -verify -fsyntax-only %s

int a[3];
int b[3];
int* pointer = a;

// expected-error@+1 {{invalid operands to binary expression ('int [3]' and 'int [3]')}}
bool equal = a == b;
// expected-error@+1 {{invalid operands to binary expression ('int [3]' and 'int [3]')}}
bool unequal = a != b;
// expected-error@+1 {{invalid operands to binary expression ('int [3]' and 'int [3]')}}
bool less = a < b;
// expected-error@+1 {{invalid operands to binary expression ('const char [2]' and 'const char [3]')}}
bool literals = "a" >= "bc";

bool decayed = +a == +b;
bool left = a == pointer;
bool right = pointer < b;
bool null = a == nullptr || 0 != b;

template <class T, class U>
concept Comparable = requires(T& t, U& u) { t == u; };
static_assert(!Comparable<int[3], int[3]>);
static_assert(Comparable<int[3], int*>);
static_assert(Comparable<int*, int[3]>);

bool parameters(int x[3], int y[3]) { return x == y; }
