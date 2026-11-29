// RUN: %cxx -verify -fsyntax-only -xc -std=c23 %s

enum Byte : unsigned char {
  byte_max = 255,
  // expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned char'}}
  byte_overflow
};

// expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned char'}}
enum ByteInit : unsigned char { byte_init = 256 };

// expected-error@+1 {{enumerator value is not representable in the underlying type 'short'}}
enum Short : short { short_init = 40000 };

enum SignedMax {
  signed_max = 9223372036854775807LL,
  // expected-warning@+1 {{no integer type can represent the incremented enumerator value}}
  signed_wrapped
};
static_assert(signed_wrapped < 0);
static_assert(sizeof(enum SignedMax) == 8);

enum UnsignedMax {
  unsigned_max = 18446744073709551615ULL,
  // expected-warning@+1 {{no integer type can represent the incremented enumerator value}}
  unsigned_wrapped
};
static_assert(unsigned_wrapped == 0);

// expected-warning@+1 {{no integral type can represent all enumerator values}}
enum TooWide { too_wide_max = 18446744073709551615ULL, too_wide_min = -1 };
static_assert(sizeof(enum TooWide) == 8);

// expected-error@+1 {{invalid application of 'sizeof' to an incomplete type 'Itself'}}
enum Itself { itself = sizeof(enum Itself) };
