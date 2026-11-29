// RUN: %cxx --target=arm64-apple-macosx -std=c23 -verify -fsyntax-only %s
// RUN: %cxx --target=aarch64-linux-gnu -std=c23 -verify -fsyntax-only %s
// expected-no-diagnostics

_Static_assert(_Generic('a', int: 1, default: 0), "character constant");
_Static_assert(_Generic(u8'a', unsigned char: 1, default: 0), "UTF-8");
_Static_assert(_Generic(u'a', unsigned short: 1, default: 0), "UTF-16");
_Static_assert(_Generic(U'a', unsigned int: 1, default: 0), "UTF-32");
_Static_assert(_Generic(L'a', __WCHAR_TYPE__: 1, default: 0), "wide");

_Static_assert(_Generic(u8"a"[0], unsigned char: 1, default: 0), "UTF-8");
_Static_assert(_Generic(u"a"[0], unsigned short: 1, default: 0), "UTF-16");
_Static_assert(_Generic(U"a"[0], unsigned int: 1, default: 0), "UTF-32");
_Static_assert(_Generic(L"a"[0], __WCHAR_TYPE__: 1, default: 0), "wide");
_Static_assert(u8"\xff"[0] == 255, "UTF-8 values are unsigned");

char ordinary[] = u8"ab";
signed char narrow[] = u8"ab";
unsigned char bytes[] = u8"ab";
unsigned short utf16[] = u"ab";
unsigned int utf32[] = U"ab";
__WCHAR_TYPE__ wide[] = L"ab";
const unsigned short qualified[] = u"ab";

_Static_assert(sizeof(ordinary) == 3 && sizeof(bytes) == 3, "UTF-8 arrays");
_Static_assert(sizeof(utf16) == 6 && sizeof(qualified) == 6, "UTF-16 array");
_Static_assert(sizeof(utf32) == 12, "UTF-32 array");
_Static_assert(sizeof(wide) == 3 * sizeof(__WCHAR_TYPE__), "wide array");
