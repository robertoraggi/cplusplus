// RUN: %cxx -verify -fsyntax-only -fvalidate-ast %s
// RUN: %cxx -toolchain macos -verify -fsyntax-only -fvalidate-ast %s
// RUN: %cxx -toolchain windows -verify -fsyntax-only -fvalidate-ast %s
// RUN: %cxx --target=spirv64-unknown-unknown -verify -fsyntax-only -fvalidate-ast %s

enum Empty {};
enum JustZero { only_zero };
static_assert(__is_same(__underlying_type(Empty), __underlying_type(JustZero)));

enum UnsignedStep {
  unsigned_last = 0xffffffffu,
  unsigned_next,
  unsigned_step = decltype(unsigned_next)(-1) > 0,
};
static_assert(unsigned_next == 0x100000000ULL);
static_assert(unsigned_step);

enum IntStep {
  int_last = 0x7fffffff,
  int_next,
  signed_step = decltype(int_next)(-1) < 0,
};
static_assert(signed_step && int_next == 0x80000000u);

enum SignedStep {
  signed_last = 0x7fffffffffffffffLL,
  signed_next,
};
static_assert(signed_next > 0 && signed_next == 0x8000000000000000ULL);

enum NegativeStep {
  negative_first = -2,
  negative_second,
  negative_third,
};
static_assert(negative_second == -1 && negative_third == 0);

enum TemporaryTypes {
  initial = 0u,
  initial_is_unsigned = __is_same(decltype(initial), unsigned),
  following = initial - 1u,
};
static_assert(initial_is_unsigned && following == 0xffffffffu);
static_assert(__is_same(decltype(initial), TemporaryTypes));

enum WideTemporaryTypes {
  wide_initial = 1ULL << 40,
  wide_following = wide_initial + 1,
  wide_initial_is_unsigned_long_long =
      __is_same(decltype(wide_initial), unsigned long long),
};
static_assert(wide_initial_is_unsigned_long_long);
static_assert(wide_following == (1ULL << 40) + 1);
static_assert(__is_same(decltype(wide_initial), WideTemporaryTypes));

enum Source : unsigned long { source = 1 };
enum FromUnscopedEnum {
  copied = source,
  copied_is_unsigned_long = __is_same(decltype(copied), unsigned long),
};
static_assert(copied_is_unsigned_long);

enum FixedTemporaryTypes : unsigned char {
  fixed_initial = 1,
  fixed_initial_is_unsigned_char =
      __is_same(decltype(fixed_initial), unsigned char),
};
static_assert(fixed_initial_is_unsigned_char);
static_assert(__is_same(decltype(fixed_initial), FixedTemporaryTypes));

enum MixedRange { mixed_low = -1, mixed_high = 0xffffffffu };
enum FullRange { full = 0xffffffffffffffffULL };
enum NegativeWideRange { negative_wide = -(1LL << 40) };

#if __SIZEOF_LONG__ == 8
using WideSigned = long;
using WideUnsigned = unsigned long;
#else
using WideSigned = long long;
using WideUnsigned = unsigned long long;
#endif

static_assert(__is_same(__underlying_type(WideTemporaryTypes), WideUnsigned));
static_assert(__is_same(__underlying_type(MixedRange), WideSigned));
static_assert(__is_same(__underlying_type(FullRange), WideUnsigned));
static_assert(__is_same(decltype(+full), WideUnsigned));
static_assert(__is_same(__underlying_type(NegativeWideRange), WideSigned));

#ifdef __SIZEOF_INT128__
enum LastSigned {
  high = static_cast<__int128>(~static_cast<unsigned __int128>(0) >> 1),
  after_high,
};
static_assert(after_high == (static_cast<unsigned __int128>(1) << 127));
static_assert(__is_same(decltype(+after_high), unsigned __int128));

enum ExtendedStep { extended_last = 0xffffffffffffffffULL, extended_next };
enum ExtendedRange { extended_low = -1, extended_high = 0xffffffffffffffffULL };
static_assert(extended_next == (__int128(1) << 64));
static_assert(__is_same(__underlying_type(ExtendedStep), unsigned __int128));
static_assert(__is_same(decltype(+extended_next), __int128));
static_assert(__is_same(__underlying_type(ExtendedRange), __int128));
static_assert(__is_same(decltype(+extended_high), __int128));
#endif

template <unsigned long long Value>
constexpr auto inferred_value() {
  enum Kind { first = Value, next, last = next + 1 };
  return last;
}

template <class T, T Value>
constexpr T fixed_value() {
  enum class Kind : T { first = Value, next };
  return T(Kind::next);
}

static_assert(inferred_value<1>() == 3);
static_assert(inferred_value<(1ULL << 40)>() == (1ULL << 40) + 2);
static_assert(fixed_value<unsigned char, 254>() == 255);
static_assert(fixed_value<long long, -2>() == -1);

enum class Tag { first };
struct Number {
  constexpr operator int() const { return 4; }
  constexpr operator Tag() const { return Tag::first; }
};
enum Inferred { from_number = Number{}, inferred_next };
static_assert(inferred_next == 5);

template <class T>
constexpr int converted_value() {
  enum class Fixed : short { first = T{}, next };
  return int(Fixed::next);
}
static_assert(converted_value<Number>() == 5);
