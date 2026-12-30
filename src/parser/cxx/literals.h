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

#pragma once

#include <cxx/cxx_fwd.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cxx {

class DiagnosticsClient;

class Literal {
 public:
  explicit Literal(std::string value) : value_(std::move(value)) {}
  virtual ~Literal();

  [[nodiscard]] auto value() const -> const std::string& { return value_; }

  [[nodiscard]] auto hashCode() const -> std::size_t;

 private:
  std::string value_;
};

class IntegerLiteral final : public Literal {
 public:
  enum class Radix {
    kDecimal,
    kHexadecimal,
    kOctal,
    kBinary,
  };

  struct Components {
    std::uint64_t value;
    std::string_view integerPart;
    std::string_view userSuffix;
    Radix radix = Radix::kDecimal;
    bool isUnsigned = false;
    bool isLongLong = false;
    bool isLong = false;
    bool hasSizeSuffix = false;
    bool isWB = false;
    bool hasComplexSuffix = false;
    int bitIntWidth = 0;

    [[nodiscard]] static auto from(std::string_view text,
                                   DiagnosticsClient* diagnostics = nullptr)
        -> Components;
  };

  explicit IntegerLiteral(std::string text);

  [[nodiscard]] auto integerValue() const -> std::uint64_t {
    return components_.value;
  }

  [[nodiscard]] auto components() const { return components_; }

  void initialize() const;

 private:
  std::uint64_t integerValue_ = 0;
  mutable Components components_;
};

class FloatLiteral final : public Literal {
 public:
  struct Components {
    enum class FloatingPointSuffix {
      kNone,
      kF,
      kL,
      kF16,
      kF32,
      kF64,
      kF128,
      kBF16,
      kQ,
    };

    double value = 0;
    long double longDoubleValue = 0;
    std::string_view literalPart;
    std::string_view userSuffix;
    FloatingPointSuffix suffix = FloatingPointSuffix::kNone;
    bool isDouble = false;
    bool isFloat = false;
    bool isLongDouble = false;
    bool hasComplexSuffix = false;

    [[nodiscard]] static auto from(std::string_view text,
                                   DiagnosticsClient* diagnostics = nullptr)
        -> Components;
  };

  explicit FloatLiteral(std::string text);

  [[nodiscard]] auto floatValue() const -> double { return components_.value; }

  [[nodiscard]] auto longDoubleValue() const -> long double {
    return components_.longDoubleValue;
  }

  [[nodiscard]] auto components() const { return components_; }

  void initialize() const;

 private:
  mutable Components components_;
};

enum class StringLiteralEncoding {
  kNone,
  kWide,
  kUtf8,
  kUtf16,
  kUtf32,
};

class StringLiteral final : public Literal {
 public:
  using Literal::Literal;

  struct Components {
    std::string value;
    std::string_view userSuffix;
    StringLiteralEncoding encoding = StringLiteralEncoding::kNone;
    bool isRaw = false;

    [[nodiscard]] static auto from(std::string_view text,
                                   StringLiteralEncoding encoding,
                                   DiagnosticsClient* diagnostics = nullptr)
        -> Components;
  };

  [[nodiscard]] auto encoding() const -> StringLiteralEncoding {
    return components_.encoding;
  }

  [[nodiscard]] auto isRaw() const -> bool { return components_.isRaw; }

  [[nodiscard]] auto stringValue() const -> std::string_view {
    return components_.value;
  };

  [[nodiscard]] auto codeUnitSize() const -> std::size_t;

  [[nodiscard]] auto charCount() const -> std::size_t;

  [[nodiscard]] auto charAt(std::size_t index) const -> std::uint32_t;

  [[nodiscard]] auto utf16CodeUnits() const -> std::vector<std::uint16_t>;

  [[nodiscard]] auto components() const { return components_; }

  void initialize(StringLiteralEncoding encoding) const;

 private:
  mutable Components components_;
};

class CharLiteral final : public Literal {
 public:
  using Literal::Literal;

  struct Components {
    int value = 0;
    int characterCount = 0;
    bool isEncodable = true;
    std::string_view prefix;
    std::string_view userSuffix;

    [[nodiscard]] static auto from(std::string_view text,
                                   DiagnosticsClient* diagnostics = nullptr)
        -> Components;
  };

  [[nodiscard]] auto charValue() const -> int { return components_.value; }

  [[nodiscard]] auto isMultiCharacter() const -> bool {
    return components_.characterCount > 1;
  }

  [[nodiscard]] auto components() const { return components_; }

  [[nodiscard]] auto encoding() const -> StringLiteralEncoding;

  void initialize() const;

 private:
  mutable Components components_;
};

[[nodiscard]] auto quoteStringLiteral(std::string_view value) -> std::string;

class CommentLiteral final : public Literal {
 public:
  using Literal::Literal;
};

}  // namespace cxx
