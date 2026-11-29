// RUN: %cxx -toolchain macos -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

struct E {};
struct G {};

struct V : virtual E {
  [[no_unique_address]] E m0;
};

struct B {
  [[no_unique_address]] V m0;
};

static_assert(sizeof(V) == 16);
static_assert(sizeof(B) == 16);

struct AfterBase : B {
  E x;
};
static_assert(__builtin_offsetof(AfterBase, x) == 8);

struct M : B {};
static_assert(sizeof(M) == 8);

struct AfterIndirectBase : M {
  E x;
};
static_assert(__builtin_offsetof(AfterIndirectBase, x) == 8);

struct AfterMember {
  M m;
  E x;
};
static_assert(sizeof(AfterMember) == 16);
static_assert(__builtin_offsetof(AfterMember, x) == 8);

struct AfterOverlappingMember {
  [[no_unique_address]] B b;
  E x;
};
static_assert(__builtin_offsetof(AfterOverlappingMember, x) == 9);

struct AfterOverlappingDerivedMember {
  [[no_unique_address]] M m;
  E x;
};
static_assert(__builtin_offsetof(AfterOverlappingDerivedMember, x) == 9);

struct OverlappingAfterBase : B {
  [[no_unique_address]] V x;
};
static_assert(sizeof(OverlappingAfterBase) == 24);
static_assert(__builtin_offsetof(OverlappingAfterBase, x) == 8);

struct Ten {
  [[no_unique_address]] G a;
  [[no_unique_address]] G b;
  [[no_unique_address]] G c;
  [[no_unique_address]] G d;
  [[no_unique_address]] G e;
  [[no_unique_address]] G f;
  [[no_unique_address]] G g;
  [[no_unique_address]] G h;
  [[no_unique_address]] G i;
  [[no_unique_address]] G j;
};
static_assert(sizeof(Ten) == 10);

struct Eight {
  [[no_unique_address]] G a;
  [[no_unique_address]] G b;
  [[no_unique_address]] G c;
  [[no_unique_address]] G d;
  [[no_unique_address]] G e;
  [[no_unique_address]] G f;
  [[no_unique_address]] G g;
  [[no_unique_address]] G h;
};
static_assert(sizeof(Eight) == 8);

struct WithinLargestEmptySubobject : B {
  E x;
  Ten ten;
};
static_assert(__builtin_offsetof(WithinLargestEmptySubobject, x) == 9);

struct AtLargestEmptySubobject : B {
  E x;
  Eight eight;
};
static_assert(__builtin_offsetof(AtLargestEmptySubobject, x) == 8);

struct HasTen {
  int i;
  Ten ten;
};

struct InheritsTen : HasTen {};

struct LargestThroughMember : B {
  E x;
  InheritsTen member;
};
static_assert(__builtin_offsetof(LargestThroughMember, x) == 9);

struct LargestThroughPointer : B {
  E x;
  InheritsTen* pointer;
};
static_assert(__builtin_offsetof(LargestThroughPointer, x) == 8);

struct VirtualTen : virtual Ten {};

struct LargestThroughVirtualBase : B {
  E x;
  VirtualTen member;
};
static_assert(__builtin_offsetof(LargestThroughVirtualBase, x) == 9);

struct OverlappingWithinLargest : B {
  [[no_unique_address]] V x;
  Ten ten;
};
static_assert(sizeof(OverlappingWithinLargest) == 40);
static_assert(__builtin_offsetof(OverlappingWithinLargest, x) == 16);
