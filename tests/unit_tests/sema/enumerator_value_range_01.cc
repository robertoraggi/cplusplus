// RUN: %cxx -verify -fsyntax-only -std=c++26 %s
// RUN: %cxx --target=spirv64-unknown-unknown -verify -fsyntax-only %s

enum Byte : unsigned char {
  byte_max = 255,
  // expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned char'}}
  byte_overflow
};

// expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned char'}}
enum ByteInit : unsigned char { byte_init = 256 };

// expected-error@+1 {{enumerator value is not representable in the underlying type 'short'}}
enum class Scoped : short { scoped = 40000 };

#ifdef __SIZEOF_INT128__
constexpr auto maximum = ~static_cast<unsigned __int128>(0);
#else
constexpr auto maximum = 0xffffffffffffffffULL;
#endif

enum UnsignedMax {
  unsigned_max = maximum,
  // expected-error@+1 {{no integral type can represent the incremented enumerator value}}
  unsigned_overflow
};

// expected-error@+1 {{no integral type can represent all enumerator values}}
enum TooWide { too_wide_max = maximum, too_wide_min = -1 };

// expected-error@+1 {{invalid application of 'sizeof' to an incomplete type 'Itself'}}
enum Itself { itself = sizeof(Itself) };

enum class BadUnsigned : unsigned {
  // expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned int'}}
  bad_unsigned = -1,
};

enum class BadBool : bool {
  false_value,
  true_value,
  // expected-error@+1 {{enumerator value is not representable in the underlying type 'bool'}}
  invalid_bool,
};

enum BadFloat {
  // expected-error@+1 {{enumerator value must have integral or unscoped enumeration type}}
  bad_float = 2.5,
};

int runtime_value = 2;
enum NotConstant {
  // expected-error@+1 {{enumerator value is not a constant expression}}
  not_constant = runtime_value,
};

enum class Source { first };
enum ScopedInitializer {
  // expected-error@+1 {{enumerator value must have integral or unscoped enumeration type}}
  scoped_initializer = Source::first,
};

struct Large {
  constexpr operator int() const { return 256; }
};
// expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned char'}}
enum class Narrow : unsigned char { value = Large{} };

template <class T, T Value>
constexpr T invalid_fixed_step() {
  enum class Kind : T {
    first = Value,
    // expected-error@+1 {{enumerator value is not representable in the underlying type 'unsigned char'}}
    next,
  };
  return T(Kind::next);
}

// expected-note@+1 {{in instantiation of function template specialization 'invalid_fixed_step<unsigned char, 255>' requested here}}
auto invalid_step = invalid_fixed_step<unsigned char, 255>();
