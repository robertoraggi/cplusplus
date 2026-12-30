// RUN: %cxx -verify -fsyntax-only %s

int x;

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
int _Nonnull x2 = 0;

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
_Nonnull int* p3 = &x;

// expected-error@+1 {{nullability qualifier '_Nullable' cannot apply to non-pointer type 'int'}}
int _Nullable* p4 = &x;

typedef int I;

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
I _Nonnull i = 0;

// expected-error@+1 {{nullability qualifier '_Nullable' conflicts with '_Nonnull'}}
int* _Nonnull _Nullable p7 = &x;

// expected-warning@+1 {{duplicate nullability qualifier '_Nonnull'}}
int* _Nonnull _Nonnull p8 = &x;

typedef int* IP;

// expected-error@+1 {{nullability qualifier '_Nullable' conflicts with '_Nonnull'}}
void f1(IP _Nonnull const _Nullable p);

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'decltype(nullptr)'}}
decltype(nullptr) _Nonnull np = nullptr;

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int [3]'}}
int a1[_Nonnull 3];

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int [4]'}}
void f2(int a[2][_Nonnull 4]);

void f3() {
  // expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int [3]'}}
  int a[_Nonnull 3];
}

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
void f4(_Nonnull int a[]);

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
void f5(int _Nonnull);

struct S {
  // expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'void ()'}}
  void f() _Nonnull;
};

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
int s1 = sizeof(int _Nonnull);

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
int c1 = (int _Nonnull)0;

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
auto n1 = new int _Nonnull;

template <typename T>
struct W {
  // expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
  T _Nonnull t;
};

// expected-note@+1 {{in instantiation of template class 'W<int>' requested here}}
W<int> w;

template <typename T>
// expected-note@+1 {{candidate function not viable: substitution failure: nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
void g(T _Nonnull);

void use() {
  g((int*)0);
  // expected-error@+1 {{no matching function for call to 'g'}}
  g(1);
}
