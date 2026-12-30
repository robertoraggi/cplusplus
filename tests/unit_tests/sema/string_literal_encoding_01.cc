// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

static_assert(sizeof("\u00e9") == 3 && sizeof("é") == 3);
static_assert(sizeof(u8"é") == 3 && u8"é"[0] == 0xc3);
static_assert(sizeof(L"é") == 2 * sizeof(wchar_t) && L"é"[0] == 0xe9);
static_assert(sizeof(u"é") == 4 && u"é"[0] == 0xe9);
static_assert(sizeof(U"é") == 8 && U"é"[0] == 0xe9);
static_assert(sizeof(u"😀") == 6);
static_assert(u"😀"[0] == 0xd83d && u"😀"[1] == 0xde00);
static_assert(sizeof(U"😀") == 8 && U"😀"[0] == 0x1f600);
static_assert(sizeof(LR"(é)") == 2 * sizeof(wchar_t) && LR"(é)"[0] == 0xe9);
static_assert(sizeof(L"é" "é") == 3 * sizeof(wchar_t));
static_assert((L"é" "é")[1] == 0xe9);

static_assert(L"\u{e9}"[0] == 0xe9 && sizeof("\u{e9}") == 3);
static_assert(U"\u{1f600}"[0] == 0x1f600);
static_assert("\x{41}1"[0] == 0x41 && sizeof("\x{41}1") == 3);
static_assert("\o{101}1"[0] == 0101 && sizeof("\o{101}1") == 3);
static_assert('\x{41}' == 'A' && '\o{101}' == 'A' && L'\u{e9}' == 0xe9);
