// RUN: %cxx -verify -fsyntax-only -xc -std=c23 %s
// RUN: %cxx --target=spirv64-unknown-unknown -verify -fsyntax-only -xc -std=c23 %s

enum Byte : unsigned char {
  byte_max = 255,
  // expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned char'}}
  byte_overflow
};

// expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned char'}}
enum ByteInit : unsigned char { byte_init = 256 };

// expected-error@+1 {{enumerator value is not representable in the underlying type 'short'}}
enum Short : short { short_init = 40000 };

#ifdef __SIZEOF_INT128__
#define MAX_UNSIGNED (~(unsigned __int128)0)
#define MAX_SIGNED ((__int128)(MAX_UNSIGNED >> 1))
#else
#define MAX_UNSIGNED 0xffffffffffffffffULL
#define MAX_SIGNED 0x7fffffffffffffffLL
#endif

enum SignedMax {
  signed_max = MAX_SIGNED,
  // expected-error@+1 {{no integral type can represent the incremented enumerator value}}
  signed_overflow
};

enum UnsignedMax {
  unsigned_max = MAX_UNSIGNED,
  // expected-error@+1 {{no integral type can represent the incremented enumerator value}}
  unsigned_overflow
};

// expected-error@+1 {{no integral type can represent all enumerator values}}
enum TooWide { too_wide_max = MAX_UNSIGNED, too_wide_min = -1 };

// expected-error@+1 {{invalid application of 'sizeof' to an incomplete type 'Itself'}}
enum Itself { itself = sizeof(enum Itself) };

enum BadBool : bool {
  false_value,
  true_value,
  // expected-error@+1 {{enumerator value is not representable in the underlying type 'bool'}}
  invalid_bool,
};

enum BadFloat {
  // expected-error@+1 {{enumerator value must have integer type}}
  bad_float = 2.5,
};

int runtime_value = 2;
enum NotConstant {
  // expected-error@+1 {{enumerator value is not a constant expression}}
  not_constant = runtime_value,
};
