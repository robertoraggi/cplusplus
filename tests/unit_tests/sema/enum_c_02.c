// RUN: %cxx -verify -fsyntax-only -xc -std=c23 --target=arm64-apple-darwin %s
// RUN: %cxx -verify -fsyntax-only -xc -std=c17 --target=x86_64-linux-gnu %s
// RUN: %cxx -verify -fsyntax-only -xc -std=c23 --target=wasm32-wasip1 %s

#define T(x)                                                            \
  _Generic((x), int: 1, unsigned: 2, long: 3, unsigned long: 4,        \
      long long: 5, unsigned long long: 6, default: 0)

#define LONG64 (sizeof(long) == sizeof(long long))
#define SIGNED64 (LONG64 ? 3 : 5)
#define UNSIGNED64 (LONG64 ? 4 : 6)

enum Small { small_a, small_b = 7 };
static_assert(T(small_a) == 1);
static_assert(T((enum Small)0) == 2);
static_assert(T(+(enum Small)0) == 2);

enum Negative { negative_a = -1 };
static_assert(T((enum Negative)0) == 1);

enum Hex { hex_a = 0x80000000, hex_b, hex_during = T(hex_a), hex_c = sizeof(hex_a) };
static_assert(hex_during == 2);
static_assert(T(hex_b) == 2);
static_assert(T((enum Hex)0) == 2);

enum Decimal { decimal_a = 2147483648, decimal_during = T(decimal_a) };
static_assert(decimal_during == SIGNED64);
static_assert(T(decimal_a) == 2);

enum SignedIncrement { signed_a = 2147483647, signed_b, signed_during = T(signed_b) };
static_assert(signed_during == SIGNED64);
static_assert(T(signed_b) == 2);

enum UnsignedIncrement { unsigned_a = 0xFFFFFFFF, unsigned_b, unsigned_during = T(unsigned_b) };
static_assert(unsigned_during == UNSIGNED64);
static_assert(T((enum UnsignedIncrement)0) == UNSIGNED64);

enum Mixed { mixed_a = -1, mixed_b = 0x80000000 };
static_assert(T((enum Mixed)0) == SIGNED64);

enum LongLong { long_long_a = 0x80000000LL, long_long_during = T(long_long_a) };
static_assert(long_long_during == 5);
static_assert(T(long_long_a) == 2);

enum Fits { fits_a = 5u, fits_during = T(fits_a) };
static_assert(fits_during == 1);

enum Fixed : long long { fixed_a = 1LL << 40 };
enum FromFixed { from_fixed_a = fixed_a, from_fixed_b, from_fixed_during = T(from_fixed_b) };
static_assert(from_fixed_during == 5);

enum FromEnum { from_enum_a = (enum Hex)0x80000000, from_enum_b,
                from_enum_during = _Generic(from_enum_a, enum Hex: 1, default: 0) };
static_assert(from_enum_during == 1);
static_assert(T(from_enum_b) == 2);

enum NegativeLong { negative_long_a = -2147483649, negative_long_b,
                    negative_long_during = T(negative_long_b) };
static_assert(negative_long_during == SIGNED64);

enum Other { other_a };
static_assert(_Generic(small_a, enum Small: 0, default: 1) == 1);
static_assert(_Generic(negative_a, enum Negative: 1, default: 0) == 1);
static_assert(_Generic(hex_a, enum Small: 0, default: 1) == 1);
static_assert(_Generic(hex_a, enum Hex: 1, default: 0) == 1);

int promoted(void) {
  enum Small value = small_a;
  return value - 1 > 0;
}
