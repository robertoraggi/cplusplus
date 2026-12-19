// RUN: %cxx -verify -fsyntax-only %s

enum E : long;
typedef enum E E;
enum E : long { e1 };
static_assert(__is_same(__underlying_type(E), long));

namespace N {
enum F : int;
}
typedef N::F F;
// expected-error@+1 {{conflicting declaration of 'F'}}
enum F : int;
