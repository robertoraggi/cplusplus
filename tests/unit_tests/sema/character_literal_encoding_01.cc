// RUN: %cxx -std=c++26 -verify -fsyntax-only %s
// expected-no-diagnostics

#if U'\u037e' != 0x37e || u'\u2060' != 0x2060 || U'\xFFFFFFFF' != 0xFFFFFFFFu
#error unexpected character literal value
#endif

#if u8'a' - 98 < 0 || u'a' - 98 < 0 || U'a' - 98 < 0
#error unexpected signed character literal
#endif

template <auto CodeUnit>
constexpr auto codeUnit = CodeUnit;

static_assert(codeUnit<U'\u037e'> == 0x37e);
static_assert(codeUnit<U'\U0001f642'> == 0x1f642);
static_assert(codeUnit<U'🙂'> == 0x1f642);
static_assert(codeUnit<u'Ω'> == 0x3a9);
static_assert(codeUnit<u'\xABCD'> == 0xabcd);
static_assert(codeUnit<L'\u20ac'> == 0x20ac);
static_assert(codeUnit<u8'\xff'> == 0xff);
static_assert(codeUnit<U'\n'> == 10);
static_assert(codeUnit<u'\0'> == 0);
static_assert(codeUnit<U'\xFFFFFFFF'> == 0xFFFFFFFFu);
