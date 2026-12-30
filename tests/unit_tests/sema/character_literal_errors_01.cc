// RUN: %cxx -std=c++26 -fsyntax-only -verify %s

auto empty = '';  // expected-error {{empty character literal}}
auto narrow = '\u20ac';  // expected-error {{character cannot be encoded as a single code unit}}
auto utf8 = u8'\u00e9';  // expected-error {{character cannot be encoded as a single code unit}}
auto utf16 = u'\U0001f600';  // expected-error {{character cannot be encoded as a single code unit}}
auto sequence = 'a\u20ac';  // expected-error {{character cannot be encoded as a single code unit}}
auto wide = L'ab';  // expected-error {{a multicharacter literal cannot have an encoding prefix}}
auto utf32 = U'ab';  // expected-error {{a multicharacter literal cannot have an encoding prefix}}
