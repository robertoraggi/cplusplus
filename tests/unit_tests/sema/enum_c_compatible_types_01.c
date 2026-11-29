// RUN: %cxx -verify -fsyntax-only -xc -std=c23 %s

enum E { A };
enum F { B };
enum G { C = -1 };
enum H : long { D };

enum E e;
enum G g;
enum H h;

unsigned *unsigned_pointer = &e;
const unsigned *const_unsigned_pointer = &e;
int *int_pointer = &g;
long *long_pointer = &h;
enum E (*bounded)[3] = (unsigned (*)[3])0;
unsigned (*unbounded)[] = (enum E (*)[2])0;

void takes_enumeration(enum E);
void (*takes_unsigned)(unsigned) = takes_enumeration;

static_assert(_Generic(e, unsigned: 1, default: 0));
static_assert(_Generic(g, int: 1, default: 0));
static_assert(_Generic(h, long: 1, default: 0));
static_assert(_Generic((unsigned)0, enum E: 1, default: 0));
static_assert(_Generic(e, enum F: 0, default: 1));

static_assert(__builtin_types_compatible_p(enum E, unsigned));
static_assert(__builtin_types_compatible_p(const enum E, unsigned));
static_assert(!__builtin_types_compatible_p(enum E, enum F));
static_assert(!__builtin_types_compatible_p(enum E, int));
static_assert(__builtin_types_compatible_p(enum E *, unsigned *));
static_assert(!__builtin_types_compatible_p(enum E *, const unsigned *));
static_assert(__builtin_types_compatible_p(int[3], int[]));
static_assert(!__builtin_types_compatible_p(int[3], int[4]));
static_assert(__builtin_types_compatible_p(enum E[3], unsigned[]));
static_assert(__builtin_types_compatible_p(void (*)(enum E), void (*)(unsigned)));
static_assert(!__builtin_types_compatible_p(void (*)(enum E), void (*)(int)));

// expected-error@+1 {{cannot initialize type 'F*' with expression of type 'E*'}}
enum F *other_enumeration_pointer = &e;

// expected-error@+1 {{cannot initialize type 'int*' with expression of type 'E*'}}
int *other_integer_pointer = &e;

// expected-error@+1 {{cannot initialize type 'void (*)(int)' with expression of type 'void (E)'}}
void (*takes_int)(int) = takes_enumeration;
