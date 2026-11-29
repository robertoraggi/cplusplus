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

#include <vector>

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
  return byte < 0x80 && byte != '"' && byte != '\\';
}

template <typename It>
inline auto skipSlash(It it, It end) -> It {
  while (it < end && *it == '\\') {
    if (it + 1 < end && it[1] == '\n') {
      it += 2;
    } else if (it + 2 < end && it[1] == '\r' && it[2] == '\n') {
      it += 3;
    } else {
      break;
    }
  }
  return it;
}

template <typename It>
inline auto peekNext(It it, It end) -> std::uint32_t {
  it = skipSlash(it, end);
  if (it < end && static_cast<unsigned char>(*it) < 0x80)
    return static_cast<unsigned char>(*it);
  return utf8::peekNext(it, end);
}

template <typename It>
inline void readNext(It& it, It end) {
  it = skipSlash(it, end);
  if (it < end && static_cast<unsigned char>(*it) < 0x80) {
    ++it;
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
class SkippedRegionScanner {
 public:
  using Iterator = std::string_view::const_iterator;

  SkippedRegionScanner(std::string_view source, Iterator pos, LanguageKind lang,
                       bool atStartOfLine, bool leadingSpace)
      : source_(source),
        first_(cbegin(source)),
        pos_(pos),
        end_(cend(source)),
        lang_(lang),
        atStartOfLine_(atStartOfLine),
        leadingSpace_(leadingSpace) {}

  void run() {
    bool firstLineSpace = false;
    if (!atStartOfLine_) {
      skipRestOfLogicalLine(pos_);
    } else {
      firstLineSpace = leadingSpace_;
    }

    int nestedDepth = 0;

    while (pos_ < end_) {
      Iterator lineStart = pos_;
      bool sawSpace = firstLineSpace;
      firstLineSpace = false;

      if (skipLinePrefix(sawSpace)) {
        continue;
      }
      if (pos_ >= end_) break;

      if (*pos_ == '#') {
        if (handleDirective(sawSpace, nestedDepth)) {
          return;
        }
      }

      skipRestOfLogicalLine(lineStart);
    }

    pos_ = end_;
    leadingSpace_ = false;
  }

  [[nodiscard]] auto position() const -> Iterator { return pos_; }

  [[nodiscard]] auto leadingSpace() const -> bool { return leadingSpace_; }

 private:
  void skipLineComment() {
    while (pos_ < end_) {
      const auto offset = source_.find('\n', pos_ - first_);
      if (offset == std::string_view::npos) {
        pos_ = end_;
        return;
      }
      auto beforeNl = first_ + offset;
      pos_ = beforeNl + 1;
      if (beforeNl > first_ && beforeNl[-1] == '\r') --beforeNl;
      if (beforeNl == first_ || beforeNl[-1] != '\\') return;
    }
  }

  void skipBlockComment() {
    while (pos_ < end_) {
      const auto offset = source_.find('*', pos_ - first_);
      if (offset == std::string_view::npos) {
        pos_ = end_;
        return;
      }
      pos_ = first_ + offset + 1;
      auto next = skipSlash(pos_, end_);
      if (next < end_ && *next == '/') {
        pos_ = next + 1;
        return;
      }
    }
  }

  [[nodiscard]] auto hasRawStringPrefix(Iterator quote,
                                        Iterator lineStart) const -> bool {
    if (lang_ != LanguageKind::kCXX || quote <= lineStart || quote[-1] != 'R') {
      return false;
    }
    Iterator pre = quote - 1;
    if (pre == lineStart || !is_idcont(static_cast<unsigned char>(pre[-1]))) {
      return true;
    }
    if (pre - 1 >= lineStart &&
        (pre[-1] == 'L' || pre[-1] == 'u' || pre[-1] == 'U')) {
      return pre - 1 == lineStart ||
             !is_idcont(static_cast<unsigned char>(pre[-2]));
    }
    if (pre - 2 >= lineStart && pre[-2] == 'u' && pre[-1] == '8') {
      return pre - 2 == lineStart ||
             !is_idcont(static_cast<unsigned char>(pre[-3]));
    }
    return false;
  }

  void skipRawString() {
    Iterator delimStart = pos_;
    while (pos_ < end_ &&
           isRawStringDelimiterChar(static_cast<unsigned char>(*pos_))) {
      ++pos_;
    }
    if (pos_ >= end_ || *pos_ != '(') return;
    const auto delimLen = static_cast<std::size_t>(pos_ - delimStart);
    ++pos_;
    while (pos_ < end_) {
      const auto close = source_.find(')', pos_ - first_);
      if (close == std::string_view::npos) {
        pos_ = end_;
        return;
      }
      pos_ = first_ + close + 1;
      if (static_cast<std::size_t>(end_ - pos_) > delimLen &&
          std::string_view(pos_, pos_ + delimLen) ==
              std::string_view(delimStart, delimStart + delimLen) &&
          pos_[delimLen] == '"') {
        pos_ += delimLen + 1;
        return;
      }
    }
  }

  void skipQuotedLiteral(char quote) {
    while (pos_ < end_ && *pos_ != quote && *pos_ != '\n') {
      if (*pos_ != '\\') {
        ++pos_;
        continue;
      }
      if (pos_ + 1 < end_ && pos_[1] == '\n') {
        pos_ += 2;
      } else if (pos_ + 2 < end_ && pos_[1] == '\r' && pos_[2] == '\n') {
        pos_ += 3;
      } else if (pos_ + 1 < end_) {
        pos_ += 2;
      } else {
        ++pos_;
      }
    }
    if (pos_ < end_ && *pos_ == quote) ++pos_;
  }

  [[nodiscard]] auto isDigitSeparator(Iterator quote, Iterator lineStart) const
      -> bool {
    if (quote <= lineStart) return false;
    if (!is_idcont(static_cast<unsigned char>(quote[-1]))) return false;
    if (quote[-1] == 'L' || quote[-1] == 'u' || quote[-1] == 'U') return false;
    if (quote - 2 >= lineStart && quote[-2] == 'u' && quote[-1] == '8') {
      return false;
    }
    return true;
  }

  void skipRestOfLogicalLine(Iterator lineStart) {
    while (pos_ < end_) {
      while (pos_ < end_) {
        const unsigned char c = static_cast<unsigned char>(*pos_);
        if (c == '\n' || c == '\\' || c == '/' || c == '"' || c == '\'') break;
        ++pos_;
      }
      if (pos_ >= end_) return;

      const char c = *pos_;
      if (c == '\n') {
        ++pos_;
        return;
      }
      if (c == '\\') {
        if (auto spliced = skipSlash(pos_, end_); spliced != pos_) {
          pos_ = spliced;
        } else {
          ++pos_;
        }
        continue;
      }
      if (c == '/') {
        auto next = skipSlash(pos_ + 1, end_);
        if (next < end_ && *next == '/') {
          pos_ = next + 1;
          skipLineComment();
          return;
        }
        if (next < end_ && *next == '*') {
          pos_ = next + 1;
          skipBlockComment();
          continue;
        }
        ++pos_;
        continue;
      }
      if (c == '"') {
        const bool isRaw = hasRawStringPrefix(pos_, lineStart);
        ++pos_;
        if (isRaw) {
          skipRawString();
        } else {
          skipQuotedLiteral('"');
        }
        continue;
      }
      if (c == '\'') {
        const bool digitSep = isDigitSeparator(pos_, lineStart);
        ++pos_;
        if (!digitSep) skipQuotedLiteral('\'');
        continue;
      }
    }
  }

  auto skipLinePrefix(bool& sawSpace) -> bool {
    while (pos_ < end_) {
      const char c = *pos_;
      if (c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f') {
        sawSpace = true;
        ++pos_;
      } else if (c == '\\') {
        if (auto spliced = skipSlash(pos_, end_); spliced != pos_) {
          pos_ = spliced;
        } else {
          break;
        }
      } else if (c == '/' && pos_ + 1 < end_ && pos_[1] == '*') {
        sawSpace = true;
        pos_ += 2;
        skipBlockComment();
      } else {
        break;
      }
    }

    if (pos_ >= end_) return false;
    if (*pos_ == '\n') {
      ++pos_;
      return true;
    }
    if (*pos_ == '/' && pos_ + 1 < end_ && pos_[1] == '/') {
      pos_ += 2;
      skipLineComment();
      return true;
    }
    return false;
  }

  [[nodiscard]] auto skipDirectiveHorizontalSpaces(Iterator p) const
      -> Iterator {
    while (p < end_) {
      if (*p == ' ' || *p == '\t') {
        ++p;
      } else if (*p == '\\') {
        if (auto spliced = skipSlash(p, end_); spliced != p) {
          p = spliced;
        } else {
          break;
        }
      } else if (*p == '/' && p + 1 < end_ && p[1] == '*') {
        p += 2;
        while (p < end_) {
          const auto offset = source_.find('*', p - first_);
          if (offset == std::string_view::npos) return end_;
          p = first_ + offset + 1;
          auto next = skipSlash(p, end_);
          if (next < end_ && *next == '/') {
            p = next + 1;
            break;
          }
        }
      } else {
        break;
      }
    }
    return p;
  }

  [[nodiscard]] auto readDirectiveName(Iterator p, std::string& scratch) const
      -> std::string_view {
    Iterator idStart = p;
    while (p < end_ && is_idcont(static_cast<unsigned char>(*p))) ++p;
    if (p >= end_ || *p != '\\') {
      return std::string_view(idStart, p);
    }
    scratch.assign(idStart, p);
    while (p < end_) {
      p = skipSlash(p, end_);
      if (p >= end_ || !is_idcont(static_cast<unsigned char>(*p))) break;
      scratch.push_back(*p);
      ++p;
    }
    return scratch;
  }

  auto handleDirective(bool sawSpace, int& nestedDepth) -> bool {
    Iterator q = skipDirectiveHorizontalSpaces(pos_ + 1);
    std::string scratch;
    const auto dir = readDirectiveName(q, scratch);

    if (dir == "if" || dir == "ifdef" || dir == "ifndef") {
      ++nestedDepth;
      return false;
    }
    if (dir == "endif") {
      if (nestedDepth == 0) {
        leadingSpace_ = sawSpace;
        return true;
      }
      --nestedDepth;
      return false;
    }
    if (nestedDepth == 0 && (dir == "elif" || dir == "elifdef" ||
                             dir == "elifndef" || dir == "else")) {
      leadingSpace_ = sawSpace;
      return true;
    }
    return false;
  }

  std::string_view source_;
  Iterator first_;
  Iterator pos_;
  Iterator end_;
  LanguageKind lang_;
  bool atStartOfLine_ = false;
  bool leadingSpace_ = false;
};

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
  const auto hasMoreChars = skipSpaces();
  if (!hasMoreChars) {
    startOfLine_ = true;
    leadingSpace_ = false;
    return false;
  }
  if (tokenStartOfLine_) {
    startOfLine_ = true;
    leadingSpace_ = tokenLeadingSpace_;
    return false;
  }
  tokenKind_ = readTokenAfterSpaces();
  return true;
}

void Lexer::skipToNextConditionalDirective() {
  SkippedRegionScanner scanner(source_, pos_, lang_, startOfLine_,
                               leadingSpace_);
  scanner.run();
  pos_ = scanner.position();
  startOfLine_ = true;
  leadingSpace_ = scanner.leadingSpace();
  currentChar_ = peekNext(pos_, end_);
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
      if (pos_ < end_ && *pos_ != '\\' &&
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
      if (classifyStringPrefix(spelling, encodingPrefix, isRawStringLiteral)) {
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
      std::vector<std::uint32_t> delimiter;
      delimiter.reserve(8);

      for (; pos_ != end_; consume()) {
        const auto ch = LA();
        if (!isRawStringDelimiterChar(ch)) break;
        delimiter.push_back(ch);
      }

      if (LA() == '(') {
        consume();
        auto lookat_delimiter = [&]() -> bool {
          if (LA() != ')') return false;
          if (LA(int(delimiter.size() + 1)) != '"') return false;
          for (std::size_t i = 0; i < delimiter.size(); ++i) {
            if (LA(int(i + 1)) != delimiter[i]) return false;
          }
          return true;
        };

        while (pos_ != end_) {
          if (lookat_delimiter()) {
            consume(int(delimiter.size() + 2));
            break;
          }
          consume();
        }
      }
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
        leadingSpace_ = tokenLeadingSpace_;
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
  const auto first = cbegin(source_);
  while (pos_ < end_) {
    const auto offset = source_.find('\n', pos_ - first);
    if (offset == std::string_view::npos) {
      pos_ = end_;
      break;
    }
    auto beforeNewline = first + offset;
    pos_ = beforeNewline;
    if (beforeNewline != first && beforeNewline[-1] == '\r') --beforeNewline;
    if (beforeNewline == first || beforeNewline[-1] != '\\') break;
    ++pos_;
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

auto Lexer::skipSpaces() -> bool {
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
    if (c == '\n') {
      tokenStartOfLine_ = true;
      tokenLeadingSpace_ = false;
      ++pos_;
      continue;
    }
    if (c == '\r' || c == '\v' || c == '\f') {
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
