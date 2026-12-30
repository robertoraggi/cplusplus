// RUN: %cxx -verify -fsyntax-only -xc %s

int x;
int* _Nonnull p1 = &x;
void f1(int a[_Nonnull static 3]);
void f2(int a[const _Nullable]);
struct S {
  int* _Nullable m;
};
typedef int* IP;
IP _Nullable q;

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int'}}
int _Nonnull y;

// expected-error@+1 {{nullability qualifier '_Nonnull' cannot apply to non-pointer type 'int [3]'}}
int a1[_Nonnull 3];

// expected-error@+1 {{nullability qualifier '_Nullable' conflicts with '_Nonnull'}}
int* _Nonnull _Nullable z;

#define _Nullable
int* _Nullable hidden;
#undef _Nullable
int* _Nullable restored;

_Static_assert(__has_feature(nullability), "");
