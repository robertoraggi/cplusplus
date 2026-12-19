// RUN: %cxx -verify -fsyntax-only %s

// expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
typedef enum __attribute__((enum_extensibility(open))) E : long E;
enum E : long { e1, e2 };
static_assert(__is_same(__underlying_type(E), long));
static_assert(sizeof(E) == sizeof(long));

// expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
enum F : short f;
static_assert(__is_same(__underlying_type(F), short));
static_assert(__is_same(decltype(f), F));

// expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
enum class C : char c;
static_assert(__is_same(decltype(c), C));
static_assert(!__is_convertible(C, int));
enum class C : char { c1 };

// expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
using Alias = enum B : int;
static_assert(__is_same(Alias, B));

// expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
enum [[deprecated]] H : int h;

struct S {
  // expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
  enum G : int g;
  // expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
  enum G : int : 3;
};
static_assert(__is_same(__underlying_type(S::G), int));

struct T {
  // expected-error@+1 {{expected a type specifier}}
  enum G : 3;
};

enum A : long;
// expected-warning@+2 {{an opaque-enum-declaration is not a defining-type-specifier}}
// expected-error@+1 {{enumeration 'A' redeclared with different underlying type}}
enum A : int a;

enum class K : int;
// expected-warning@+2 {{an opaque-enum-declaration is not a defining-type-specifier}}
// expected-error@+1 {{enumeration 'K' redeclared with different scopedness}}
enum K : int k;

// expected-warning@+2 {{an opaque-enum-declaration is not a defining-type-specifier}}
// expected-error@+1 {{opaque enumeration declaration cannot have a qualified name}}
enum S::G : int q;

template <typename U>
struct X {
  // expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
  enum Y : U y;
};
static_assert(__is_same(__underlying_type(decltype(X<short>::y)), short));
static_assert(__is_same(decltype(X<short>::y), X<short>::Y));

auto conditional(bool c, E* p) -> E* { return c ? new enum E : p; }

void condition() {
  // expected-warning@+1 {{an opaque-enum-declaration is not a defining-type-specifier}}
  if (enum L : int l = L()) {
  }
}
