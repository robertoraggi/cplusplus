// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

// expected-no-diagnostics

struct Array {
  int elements[0];
};
union Alternatives {
  int elements[0];
};
struct Empty {};
struct EmptyElements {
  Empty elements[0];
};
struct Nested {
  Array array;
};
struct Inherited : Array {};
struct Overlapping {
  [[no_unique_address]] Array array;
};
struct Repeated {
  Array arrays[4];
};
static_assert(sizeof(Array) == 0);
static_assert(sizeof(Alternatives) == 0);
static_assert(sizeof(EmptyElements) == 0);
static_assert(sizeof(Nested) == 0);
static_assert(sizeof(Inherited) == 0);
static_assert(sizeof(Overlapping) == 0);
static_assert(sizeof(Repeated) == 0);
static_assert(alignof(Array) == alignof(int));
static_assert(!__is_empty(Array));

struct UnnamedBitField {
  int : 0;
};
struct NoUniqueAddress {
  [[no_unique_address]] Empty empty;
};
struct EmptyBase : Empty {
  int elements[0];
};
struct Trailing {
  char size;
  Array array;
};
static_assert(sizeof(Empty) == 1);
static_assert(sizeof(UnnamedBitField) == 1);
static_assert(sizeof(NoUniqueAddress) == 1);
static_assert(sizeof(EmptyBase) == sizeof(int));
static_assert(sizeof(Trailing) == sizeof(int));
