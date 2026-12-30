// RUN: %cxx -std=c++26 -fsyntax-only -verify %s
// expected-no-diagnostics

static_assert(__is_same(decltype('a'), char));
static_assert(__is_same(decltype('ab'), int));
static_assert('ab' == 0x6162);
static_assert('ABCD' == 0x41424344);
static_assert('\377\376' == 0xfffe);
static_assert('\377\376\375\374' == static_cast<int>(0xfffefdfc));
static_assert('\n\0' == 0x0a00);

#if 'ab' != 0x6162
#error
#endif

template <int Code>
struct Tag;
using Name = Tag<'ABCD'>;
static_assert(__is_same(Name, Tag<0x41424344>));

static_assert(u8'a' == 0x61);
static_assert(u'\u20ac' == 0x20ac);
static_assert(U'\U0001f600' == 0x1f600);
