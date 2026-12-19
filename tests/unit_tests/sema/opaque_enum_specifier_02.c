// RUN: %cxx -verify -fsyntax-only -xc %s

// expected-warning@+1 {{an enum specifier of the form 'enum identifier enum-type-specifier' may not appear except in a declaration of the form 'enum identifier enum-type-specifier ;'}}
typedef enum F : short F;
enum F : short { f1 };
_Static_assert(sizeof(F) == sizeof(short), "");

// expected-warning@+2 {{an enum specifier of the form 'enum identifier enum-type-specifier' may not appear except in a declaration of the form 'enum identifier enum-type-specifier ;'}}
// expected-error@+1 {{an enum specifier without an enumerator list shall not have an attribute specifier sequence}}
enum [[deprecated]] G : int g;

enum E : long { e1 };
int selected = _Generic(e1, enum E : 1, default: 2);

struct S {
  enum E : 3;
};
