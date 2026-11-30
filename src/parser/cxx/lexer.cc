// Copyright (c) 2026 Roberto Raggi <roberto.raggi@gmail.com>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <cxx/lexer.h>
#include <cxx/private/c_keywords-priv.h>
#include <cxx/private/keywords-priv.h>
#include <cxx/private/sve_types-priv.h>
#include <cxx/private/utf8.h>

#include <algorithm>

namespace cxx {

inline namespace {

enum class EncodingPrefix { kNone, kWide, kUtf8, kUtf16, kUtf32 };

[[nodiscard]] inline auto isRawStringDelimiterChar(std::uint32_t ch) -> bool {
  return ch >= 0x21 && ch <= 0x7e && ch != '(' && ch != ')' && ch != '\\';
}

inline auto classifyStringPrefix(std::string_view text, EncodingPrefix& enc,
                                 bool& isRaw) -> bool {
  if (text.size() == 1) {
    switch (text[0]) {
      case 'R':
        enc = EncodingPrefix::kNone;
        isRaw = true;
        return true;
      case 'L':
        enc = EncodingPrefix::kWide;
        isRaw = false;
        return true;
      case 'u':
        enc = EncodingPrefix::kUtf16;
        isRaw = false;
        return true;
      case 'U':
        enc = EncodingPrefix::kUtf32;
        isRaw = false;
        return true;
      default:
        return false;
    }
  }
  if (text.size() == 2) {
    if (text == "u8") {
      enc = EncodingPrefix::kUtf8;
      isRaw = false;
      return true;
    }
    if (text == "LR") {
      enc = EncodingPrefix::kWide;
      isRaw = true;
      return true;
    }
    if (text == "uR") {
      enc = EncodingPrefix::kUtf16;
      isRaw = true;
      return true;
    }
    if (text == "UR") {
      enc = EncodingPrefix::kUtf32;
      isRaw = true;
      return true;
    }
    return false;
  }
  if (text.size() == 3 && text == "u8R") {
    enc = EncodingPrefix::kUtf8;
    isRaw = true;
    return true;
  }
  return false;
}

inline auto classifyCharPrefix(std::string_view text, EncodingPrefix& enc)
    -> bool {
  if (text.size() == 1) {
    switch (text[0]) {
      case 'L':
        enc = EncodingPrefix::kWide;
        return true;
      case 'u':
        enc = EncodingPrefix::kUtf16;
        return true;
      case 'U':
        enc = EncodingPrefix::kUtf32;
        return true;
      default:
        return false;
    }
  }
  if (text.size() == 2 && text == "u8") {
    enc = EncodingPrefix::kUtf8;
    return true;
  }
  return false;
}

constexpr auto is_digit(std::uint32_t ch) -> bool {
  return ch >= '0' && ch <= '9';
}

constexpr auto is_alpha(std::uint32_t ch) -> bool {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
}

constexpr auto is_space(std::uint32_t ch) -> bool {
  return ch == ' ' || (ch >= '\t' && ch <= '\r');
}

constexpr auto is_idcont(std::uint32_t ch) -> bool {
  return ch == '_' || ch == '$' || is_alpha(ch) || is_digit(ch);
}

constexpr auto is_plain_number_char(char ch) -> bool {
  const auto byte = static_cast<unsigned char>(ch);
  return is_idcont(byte) && byte != 'e' && byte != 'E' && byte != 'p' &&
         byte != 'P';
}

constexpr auto is_plain_string_char(char ch) -> bool {
  const auto byte = static_cast<unsigned char>(ch);
  return byte < 0x80 && byte != '"' && byte != '\\' && byte != '\n' &&
         byte != '\r';
}

template <typename It>
[[nodiscard]] auto skipNewline(It it, It end) -> It {
  if (*it == '\n') return it + 1;
  if (*it != '\r') return it;
  ++it;
  if (it < end && *it == '\n') ++it;
  return it;
}

template <typename It>
inline auto skipSlash(It it, It end) -> It {
  while (it < end && *it == '\\') {
    auto newline = it + 1;
    while (newline < end && (*newline == ' ' || *newline == '\t' ||
                             *newline == '\v' || *newline == '\f')) {
      ++newline;
    }
    if (newline == end) break;
    auto next = skipNewline(newline, end);
    if (next == newline) break;
    it = next;
  }
  return it;
}

template <typename It>
inline auto peekNext(It it, It end) -> std::uint32_t {
  it = skipSlash(it, end);
  if (it < end && static_cast<unsigned char>(*it) < 0x80) {
    return *it == '\r' ? '\n' : static_cast<unsigned char>(*it);
  }
  return utf8::peekNext(it, end);
}

template <typename It>
inline void readNext(It& it, It end) {
  it = skipSlash(it, end);
  if (it < end && static_cast<unsigned char>(*it) < 0x80) {
    if (*it == '\r') {
      it = skipNewline(it, end);
    } else {
      ++it;
    }
    return;
  }
  (void)utf8::next(it, end);
}

template <typename It>
inline auto advance(It& it, int n, It begin, It end) -> bool {
  for (; n > 0; --n) {
    if (it == end) return false;
    readNext(it, end);
  }
  for (; n < 0; ++n) {
    if (it == begin) return false;
    (void)utf8::prior(it, begin);
  }
  return true;
}

template <typename It>
inline auto skipBOM(It& it, It end) -> bool {
  if (it < end && *it == '\xEF') {
    if (it + 1 < end && it[1] == '\xBB') {
      if (it + 2 < end && it[2] == '\xBF') {
        it += 3;
        return true;
      }
    }
  }
  return false;
}
}  // namespace

Lexer::Lexer(std::string_view source, LanguageKind lang)
    : source_(source), pos_(cbegin(source_)), end_(cend(source_)), lang_(lang) {
  hasBOM_ = skipBOM(pos_, end_);
  currentChar_ = peekNext(pos_, end_);
}

Lexer::Lexer(std::string buffer, LanguageKind lang)
    : buffer_(std::move(buffer)),
      source_(buffer_),
      pos_(cbegin(source_)),
      end_(cend(source_)),
      lang_(lang) {
  hasBOM_ = skipBOM(pos_, end_);
  currentChar_ = peekNext(pos_, end_);
}

void Lexer::consume() {
  readNext(pos_, end_);
  currentChar_ = peekNext(pos_, end_);
}

void Lexer::consume(int n) {
  (void)advance(pos_, n, cbegin(source_), end_);
  currentChar_ = peekNext(pos_, end_);
}

void Lexer::stripLineSplicesFromCurrentToken(
    std::string_view::const_iterator rawBegin,
    std::string_view::const_iterator rawEnd) {
  auto tokenStart = cbegin(source_) + tokenPos_;
  auto it = tokenStart;
  auto tokenEnd = pos_;
  bool spliced = false;
  while (it < tokenEnd) {
    if (it >= rawBegin && it < rawEnd) {
      if (spliced) text_.append(it, rawEnd);
      it = rawEnd;
      continue;
    }
    auto after = skipSlash(it, tokenEnd);
    if (after != it) {
      if (!spliced) {
        text_.assign(tokenStart, it);
        spliced = true;
      }
      it = after;
      continue;
    }
    if (spliced) text_.push_back(*it);
    ++it;
  }
  tokenIsClean_ = !spliced;
}

void Lexer::stripLineSplicesFromCurrentToken() {
  stripLineSplicesFromCurrentToken(end_, end_);
}

auto Lexer::LA(int n) const -> std::uint32_t {
  auto it = pos_;
  if (!advance(it, n, cbegin(source_), end_)) return 0;
  return peekNext(it, end_);
}

auto Lexer::nextOnSameLine() -> bool {
  if (!skipSpaces(true)) return false;
  tokenKind_ = readTokenAfterSpaces();
  return true;
}

auto Lexer::nextDirective() -> TokenKind {
  auto hasToken = skipSpaces();
  while (hasToken) {
    if (tokenStartOfLine_ && (LA() == '#' || LA() == '%')) {
      tokenKind_ = readTokenAfterSpaces();
      if (tokenKind_ == TokenKind::T_HASH) return tokenKind_;
      hasToken = skipSpaces();
      continue;
    }

    const auto special = std::find_if(pos_, end_, [](char ch) {
      switch (ch) {
        case '\n':
        case '\r':
        case '/':
        case '\\':
        case '"':
        case '\'':
          return true;
        default:
          return false;
      }
    });
    if (special == end_ || *special == '\n' || *special == '\r' ||
        (*special == '/' && special != pos_)) {
      pos_ = special;
      hasToken = skipSpaces();
      continue;
    }

    for (auto start = special; start != pos_; --start) {
      if (is_space(start[-1])) {
        pos_ = start;
        currentChar_ = peekNext(pos_, end_);
        break;
      }
    }
    do {
      (void)readTokenAfterSpaces();
      hasToken = skipSpaces();
    } while (hasToken && !tokenStartOfLine_ && pos_ <= special);
  }
  return next();
}

auto Lexer::readToken() -> TokenKind {
  const auto hasMoreChars = skipSpaces();

  if (!hasMoreChars) {
    tokenIsClean_ = true;
    tokenValue_ = {};
    tokenPos_ = int(pos_ - cbegin(source_));
    text_.clear();
    return TokenKind::T_EOF_SYMBOL;
  }

  return readTokenAfterSpaces();
}

[[nodiscard]] constexpr auto singleCharPunctuator(std::uint32_t ch)
    -> TokenKind {
  switch (ch) {
    case '(':
      return TokenKind::T_LPAREN;
    case ')':
      return TokenKind::T_RPAREN;
    case '{':
      return TokenKind::T_LBRACE;
    case '}':
      return TokenKind::T_RBRACE;
    case '[':
      return TokenKind::T_LBRACKET;
    case ']':
      return TokenKind::T_RBRACKET;
    case ';':
      return TokenKind::T_SEMICOLON;
    case ',':
      return TokenKind::T_COMMA;
    case '~':
      return TokenKind::T_TILDE;
    case '?':
      return TokenKind::T_QUESTION;
    default:
      return TokenKind::T_EOF_SYMBOL;
  }
}

auto Lexer::readTokenAfterSpaces() -> TokenKind {
  tokenIsClean_ = true;
  tokenValue_ = {};
  tokenPos_ = int(pos_ - cbegin(source_));
  text_.clear();

  const auto ch = LA();

  if (const auto punct = singleCharPunctuator(ch);
      punct != TokenKind::T_EOF_SYMBOL) {
    if (pos_ < end_ && *pos_ == static_cast<char>(ch)) {
      ++pos_;
      if (pos_ < end_ && *pos_ != '\\' && *pos_ != '\r' &&
          static_cast<unsigned char>(*pos_) < 0x80) {
        currentChar_ = static_cast<unsigned char>(*pos_);
      } else {
        currentChar_ = peekNext(pos_, end_);
      }
    } else {
      consume();
    }
    return punct;
  }

  if (is_digit(ch)) {
    bool integer_literal = true;
    bool is_hex = false;

    if (ch == '0' && (LA(1) == 'x' || LA(1) == 'X')) {
      is_hex = true;
    }

    while (pos_ != end_) {
      auto scan = pos_;
      while (scan < end_ && is_plain_number_char(*scan)) ++scan;
      if (scan != pos_) {
        pos_ = scan;
        currentChar_ = peekNext(pos_, end_);
        if (pos_ == end_) break;
      }
      const auto ch = LA();
      if (pos_ + 1 < end_ &&
          (!is_hex && (ch == 'e' || ch == 'E') ||
           (is_hex && (ch == 'p' || ch == 'P'))) &&
          (LA(1) == '+' || LA(1) == '-')) {
        consume(2);
        integer_literal = false;
      } else if (pos_ + 1 < end_ &&
                 (!is_hex && (ch == 'e' || ch == 'E') ||
                  (is_hex && (ch == 'p' || ch == 'P'))) &&
                 is_digit(LA(1))) {
        consume(1);
        integer_literal = false;
      } else if (pos_ + 1 < end_ && ch == '\'' && is_idcont(LA(1))) {
        consume();
      } else if (is_idcont(ch)) {
        consume();
      } else if (ch == '.') {
        consume();
        integer_literal = false;
      } else {
        break;
      }
    }
    stripLineSplicesFromCurrentToken();
    return integer_literal ? TokenKind::T_INTEGER_LITERAL
                           : TokenKind::T_FLOATING_POINT_LITERAL;
  }

  EncodingPrefix encodingPrefix = EncodingPrefix::kNone;

  bool isRawStringLiteral = false;

  if (is_alpha(ch) || ch == '_' || ch == '$') {
    std::string_view spelling;
    if (pos_ < end_ && *pos_ == static_cast<char>(ch)) {
      auto scan = pos_ + 1;
      while (scan < end_ && is_idcont(static_cast<unsigned char>(*scan)))
        ++scan;
      if (scan >= end_ || *scan != '\\') {
        spelling = source_.substr(pos_ - cbegin(source_), scan - pos_);
        pos_ = scan;
        currentChar_ = peekNext(pos_, end_);
      }
    }
    if (spelling.empty()) {
      do {
        text_ += static_cast<char>(LA());
        consume();
      } while (pos_ != end_ && is_idcont(LA()));
      spelling = text_;
    }

    bool isStringOrCharacterLiteral = false;

    if (pos_ != end_ && LA() == '"') {
      if (classifyStringPrefix(spelling, encodingPrefix, isRawStringLiteral) &&
          (!isRawStringLiteral || lang_ == LanguageKind::kCXX)) {
        isStringOrCharacterLiteral = true;
      }
    } else if (pos_ != end_ && LA() == '\'') {
      if (classifyCharPrefix(spelling, encodingPrefix)) {
        isStringOrCharacterLiteral = true;
      }
    }

    if (!isStringOrCharacterLiteral) {
      tokenIsClean_ = spelling.length() == tokenLength();

      if (preprocessing_) return TokenKind::T_IDENTIFIER;

      return classifyKeyword(spelling, lang_, TripleArch::kUnknown,
                             &tokenValue_.intValue);
    }
  }

  if (LA() == '"') {
    auto rawBegin = end_;
    auto rawEnd = end_;
    if (isRawStringLiteral) rawBegin = skipSlash(pos_, end_);
    consume();

    if (isRawStringLiteral) {
      const auto delimiterStart = pos_;
      while (pos_ < end_ && pos_ - delimiterStart < 16 &&
             isRawStringDelimiterChar(static_cast<unsigned char>(*pos_))) {
        ++pos_;
      }
      if (pos_ < end_ && *pos_ == '(') {
        const std::string_view delimiter(delimiterStart, pos_);
        auto offset = static_cast<std::size_t>(pos_ - cbegin(source_)) + 1;
        pos_ = end_;
        while ((offset = source_.find(')', offset)) != std::string_view::npos) {
          const auto tail = source_.substr(++offset);
          if (tail.starts_with(delimiter) && tail.size() > delimiter.size() &&
              tail[delimiter.size()] == '"') {
            pos_ = cbegin(source_) + offset + delimiter.size() + 1;
            break;
          }
        }
      }
      currentChar_ = peekNext(pos_, end_);
      rawEnd = pos_;
    } else {
      while (pos_ != end_) {
        auto scan = pos_;
        while (scan < end_ && is_plain_string_char(*scan)) ++scan;
        if (scan != pos_) {
          pos_ = scan;
          currentChar_ = peekNext(pos_, end_);
          if (pos_ == end_) break;
        }
        if (LA() == '\n') break;
        if (LA() == '"') {
          consume();
          break;
        } else if (pos_ + 1 < end_ && LA() == '\\') {
          consume(2);
        } else {
          consume();
        }
      }
    }

    bool ud = false;
    if (lang_ == LanguageKind::kCXX) {
      if (is_alpha(LA()) || LA() == '_' || LA() == '$') {
        ud = true;
        do {
          consume();
        } while (pos_ != end_ && is_idcont(LA()));
      }
    }

    stripLineSplicesFromCurrentToken(rawBegin, rawEnd);

    if (ud) return TokenKind::T_USER_DEFINED_STRING_LITERAL;

    switch (encodingPrefix) {
      case EncodingPrefix::kWide:
        return TokenKind::T_WIDE_STRING_LITERAL;
      case EncodingPrefix::kUtf8:
        return TokenKind::T_UTF8_STRING_LITERAL;
      case EncodingPrefix::kUtf16:
        return TokenKind::T_UTF16_STRING_LITERAL;
      case EncodingPrefix::kUtf32:
        return TokenKind::T_UTF32_STRING_LITERAL;
        // case TokenKind::kNone:
      default:
        return TokenKind::T_STRING_LITERAL;
    }  // switch
  }

  if (LA() == '\'') {
    consume();
    while (pos_ != end_ && LA() != '\'' && LA() != '\n') {
      if (pos_ + 1 < end_ && LA() == '\\') {
        consume(2);
      } else {
        consume();
      }
    }
    if (LA() == '\'') {
      consume();
    }

    if (lang_ == LanguageKind::kCXX &&
        (is_alpha(LA()) || LA() == '_' || LA() == '$')) {
      do {
        consume();
      } while (pos_ != end_ && is_idcont(LA()));
    }

    stripLineSplicesFromCurrentToken();
    return TokenKind::T_CHARACTER_LITERAL;
  }

  if (pos_ + 1 < end_ && LA() == '.' && is_digit(LA(1))) {
    consume();
    while (pos_ != end_) {
      const auto ch = LA();
      if (pos_ + 1 < end_ &&
          (ch == 'e' || ch == 'E' || ch == 'p' || ch == 'P') &&
          (LA(1) == '+' || LA(1) == '-')) {
        consume(2);
      } else if (pos_ + 1 < end_ && ch == '\'' && is_idcont(LA(1))) {
        consume();
      } else if (is_idcont(ch)) {
        consume();
      } else {
        break;
      }
    }
    stripLineSplicesFromCurrentToken();
    return TokenKind::T_FLOATING_POINT_LITERAL;
  }

  const auto kind = readPunctuator();
  if (tokenLength() >= 4 && kind != TokenKind::T_COMMENT) {
    stripLineSplicesFromCurrentToken();
  }
  return kind;
}

auto Lexer::readPunctuator() -> TokenKind {
  const auto ch = LA();
  consume();

  switch (ch) {
    case '#':
      if (pos_ != end_ && LA() == '#') {
        consume();
        return TokenKind::T_HASH_HASH;
      }
      return TokenKind::T_HASH;

    case '=':
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_EQUAL_EQUAL;
      }
      return TokenKind::T_EQUAL;

    case ',':
      return TokenKind::T_COMMA;

    case '~':
      return TokenKind::T_TILDE;

    case '{':
      return TokenKind::T_LBRACE;

    case '}':
      return TokenKind::T_RBRACE;

    case '[':
      return TokenKind::T_LBRACKET;

    case ']':
      return TokenKind::T_RBRACKET;

    case '(':
      return TokenKind::T_LPAREN;

    case ')':
      return TokenKind::T_RPAREN;

    case ';':
      return TokenKind::T_SEMICOLON;

    case ':':
      if (LA() == '>') {
        consume();
        return TokenKind::T_RBRACKET;
      }
      if (pos_ != end_ && LA() == ':') {
        consume();
        return TokenKind::T_COLON_COLON;
      }
      return TokenKind::T_COLON;

    case '.':
      if (pos_ + 1 < end_ && LA() == '.' && LA(1) == '.') {
        consume(2);
        return TokenKind::T_DOT_DOT_DOT;
      } else if (pos_ != end_ && LA() == '*') {
        consume();
        return TokenKind::T_DOT_STAR;
      }
      return TokenKind::T_DOT;

    case '?':
      return TokenKind::T_QUESTION;

    case '*':
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_STAR_EQUAL;
      }
      return TokenKind::T_STAR;

    case '%':
      if (LA() == ':') {
        consume();
        if (LA() == '%' && LA(1) == ':') {
          consume(2);
          return TokenKind::T_HASH_HASH;
        }
        return TokenKind::T_HASH;
      }
      if (LA() == '>') {
        consume();
        return TokenKind::T_RBRACE;
      }
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_PERCENT_EQUAL;
      }
      return TokenKind::T_PERCENT;

    case '^':
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_CARET_EQUAL;
      } else if (pos_ != end_ && LA() == '^') {
        consume();
        return TokenKind::T_CARET_CARET;
      }
      return TokenKind::T_CARET;

    case '&':
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_AMP_EQUAL;
      } else if (pos_ != end_ && LA() == '&') {
        consume();
        return TokenKind::T_AMP_AMP;
      }
      return TokenKind::T_AMP;

    case '|':
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_BAR_EQUAL;
      } else if (pos_ != end_ && LA() == '|') {
        consume();
        return TokenKind::T_BAR_BAR;
      }
      return TokenKind::T_BAR;

    case '!':
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_EXCLAIM_EQUAL;
      }
      return TokenKind::T_EXCLAIM;

    case '+':
      if (pos_ != end_ && LA() == '+') {
        consume();
        return TokenKind::T_PLUS_PLUS;
      } else if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_PLUS_EQUAL;
      }
      return TokenKind::T_PLUS;

    case '-':
      if (pos_ != end_ && LA() == '-') {
        consume();
        return TokenKind::T_MINUS_MINUS;
      } else if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_MINUS_EQUAL;
      } else if (pos_ != end_ && LA() == '>') {
        consume();
        if (pos_ != end_ && LA() == '*') {
          consume();
          return TokenKind::T_MINUS_GREATER_STAR;
        }
        return TokenKind::T_MINUS_GREATER;
      }
      return TokenKind::T_MINUS;

    case '<':
      if (LA() == ':') {
        if (lang_ == LanguageKind::kCXX && LA(1) == ':' && LA(2) != ':' &&
            LA(2) != '>') {
          return TokenKind::T_LESS;
        }
        consume();
        return TokenKind::T_LBRACKET;
      }
      if (LA() == '%') {
        consume();
        return TokenKind::T_LBRACE;
      }
      if (pos_ != end_ && LA() == '=') {
        consume();
        if (pos_ != end_ && LA() == '>') {
          consume();
          return TokenKind::T_LESS_EQUAL_GREATER;
        }
        return TokenKind::T_LESS_EQUAL;
      } else if (pos_ != end_ && LA() == '<') {
        consume();
        if (pos_ != end_ && LA() == '=') {
          consume();
          return TokenKind::T_LESS_LESS_EQUAL;
        }
        return TokenKind::T_LESS_LESS;
      }
      return TokenKind::T_LESS;

    case '>':
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_GREATER_EQUAL;
      } else if (pos_ != end_ && LA() == '>') {
        if (LA(1) == '=') {
          consume(2);
          return TokenKind::T_GREATER_GREATER_EQUAL;
        } else if (preprocessing_) {
          consume();
          return TokenKind::T_GREATER_GREATER;
        }

        tokenValue_.tokenKindValue = TokenKind::T_GREATER_GREATER;
      }
      return TokenKind::T_GREATER;

    case '/': {
      if (keepComments_ && LA() == '/') {
        consume();
        skipLineComment();
        return TokenKind::T_COMMENT;
      }
      if (keepComments_ && LA() == '*') {
        consume();
        skipBlockComment();
        leadingSpace_ = true;
        startOfLine_ = tokenStartOfLine_;
        return TokenKind::T_COMMENT;
      }
      if (pos_ != end_ && LA() == '=') {
        consume();
        return TokenKind::T_SLASH_EQUAL;
      }
      return TokenKind::T_SLASH;
    }
  }

  return TokenKind::T_ERROR;
}  // namespace cxx

void Lexer::skipLineComment() {
  while (pos_ < end_) {
    const auto offset = source_.find_first_of("\\\r\n", pos_ - cbegin(source_));
    pos_ = offset == std::string_view::npos ? end_ : cbegin(source_) + offset;
    if (pos_ == end_ || *pos_ != '\\') break;
    auto next = skipSlash(pos_, end_);
    pos_ = next == pos_ ? pos_ + 1 : next;
  }
  currentChar_ = peekNext(pos_, end_);
}

void Lexer::skipBlockComment() {
  const auto first = cbegin(source_);
  while (pos_ != end_) {
    const auto offset = source_.find('*', pos_ - first);
    pos_ = offset == std::string_view::npos ? end_ : first + offset;
    currentChar_ = peekNext(pos_, end_);
    if (pos_ == end_) break;
    if (pos_ + 1 < end_ && LA() == '*' && LA(1) == '/') {
      consume(2);
      break;
    }
    consume();
  }
}

auto Lexer::skipSpaces(bool sameLine) -> bool {
  tokenLeadingSpace_ = leadingSpace_;
  tokenStartOfLine_ = startOfLine_;

  while (pos_ != end_) {
    const unsigned char c = static_cast<unsigned char>(*pos_);
    if (c == ' ' || c == '\t') {
      tokenLeadingSpace_ = true;
      do {
        ++pos_;
      } while (pos_ < end_ && (*pos_ == ' ' || *pos_ == '\t'));
      continue;
    }
    if (c == '\n' || c == '\r') {
      if (sameLine) return false;
      tokenStartOfLine_ = true;
      tokenLeadingSpace_ = false;
      pos_ = skipNewline(pos_, end_);
      continue;
    }
    if (c == '\v' || c == '\f') {
      tokenLeadingSpace_ = true;
      ++pos_;
      continue;
    }
    if (c == '\\') {
      if (auto spliced = skipSlash(pos_, end_); spliced != pos_) {
        pos_ = spliced;
        continue;
      }
      break;
    }
    if (c == '/' && !keepComments_ && pos_ + 1 < end_) {
      const auto nextPos = skipSlash(pos_ + 1, end_);
      if (nextPos < end_ && *nextPos == '/') {
        pos_ = nextPos + 1;
        skipLineComment();
        continue;
      }
      if (nextPos < end_ && *nextPos == '*') {
        pos_ = nextPos + 1;
        skipBlockComment();
        tokenLeadingSpace_ = true;
        continue;
      }
    }
    break;
  }

  currentChar_ = peekNext(pos_, end_);
  leadingSpace_ = false;
  startOfLine_ = false;

  return pos_ != end_;
}

auto Lexer::classifyKeyword(const std::string_view& text, LanguageKind lang,
                            TripleArch arch, int* aliasId) -> TokenKind {
  const auto size = static_cast<int>(text.size());
  int value = 0;
  auto kind = lang == LanguageKind::kCXX ? classify(text.data(), size, value)
                                         : classifyC(text.data(), size, value);
  if (aliasId) *aliasId = value;
  if (kind != TokenKind::T_IDENTIFIER) return kind;
  if (arch != TripleArch::kAArch64) return kind;
  return classifySveType(text.data(), size);
}

void Lexer::clearBuffer() { buffer_.clear(); }

}  // namespace cxx
