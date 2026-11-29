// RUN: %cxx -verify -fsyntax-only -xc -std=c23 %s

enum Later *later_pointer;
enum Later { later_a, later_b };
enum Later later = later_b;
static_assert(sizeof(enum Later) == sizeof(unsigned));

enum Never *never_pointer;

// expected-error@+1 {{invalid application of 'sizeof' to an incomplete type 'Never'}}
static_assert(sizeof(enum Never) > 0);

struct Tentative tentative_structure;
enum TentativeEnumeration tentative_enumeration;
struct Tentative { int x; };
enum TentativeEnumeration { tentative_a = 7 };

// expected-error@+1 {{invalid application of 'sizeof' to an incomplete type 'Itself'}}
enum Itself { itself_a = sizeof(enum Itself) };

void block_scope(void) {
  enum Local *local_pointer;
  enum Local { local_a };
  enum Local local = local_a;
  (void)local_pointer;
  (void)local;
  // expected-error@+1 {{variable has incomplete type 'Missing'}}
  enum Missing missing;
}

int use_tentative(void) {
  return tentative_structure.x + tentative_enumeration;
}
