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

#include <cxx/const_int.h>
#include <cxx/position_independence.h>
#include <cxx/triple.h>
#include <cxx/types_fwd.h>

#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace cxx {

enum class DeviceProfile { kNone, kVulkan11F32 };

[[nodiscard]] auto to_string(DeviceProfile profile) -> std::string_view;

enum class ClassValueAbiKind {
  kDefault,
  kSingleScalar,
  kAArch64,
  kX86_64,
};

enum class AbiPodDefinition {
  kCxx03UserProvided,
  kCxx03UserDeclared,
  kCxx11,
};

enum class FramePointerKind {
  kNone,
  kNonLeaf,
  kAll,
};

[[nodiscard]] auto to_string(FramePointerKind kind) -> std::string_view;

struct ComplexParts {
  long double real = 0;
  long double imag = 0;
};

struct FloatingPointFormat {
  int exponentBits = 0;
  int significandDigits = 0;
  bool explicitIntegerBit = false;

  friend auto operator==(const FloatingPointFormat&, const FloatingPointFormat&)
      -> bool = default;

  [[nodiscard]] auto fractionBits() const -> int;
  [[nodiscard]] auto maxExponent() const -> int;
  [[nodiscard]] auto representsInteger(std::intmax_t value) const -> bool;
  [[nodiscard]] auto rangeContains(double value) const -> bool;
  [[nodiscard]] auto representation(float value) const -> ConstInt::UWide;
  [[nodiscard]] auto representation(double value) const -> ConstInt::UWide;
  [[nodiscard]] auto representation(long double value) const -> ConstInt::UWide;
  [[nodiscard]] auto value(ConstInt::UWide representation) const -> double;
  [[nodiscard]] auto rounded(
      long double value,
      std::strong_ordering excess = std::strong_ordering::equal) const
      -> long double;
  [[nodiscard]] auto sum(long double left, long double right) const
      -> long double;
  [[nodiscard]] auto difference(long double left, long double right) const
      -> long double;
  [[nodiscard]] auto product(long double left, long double right) const
      -> long double;
  [[nodiscard]] auto quotient(long double left, long double right) const
      -> long double;
  [[nodiscard]] auto product(const ComplexParts& left,
                             const ComplexParts& right) const -> ComplexParts;
  [[nodiscard]] auto quotient(const ComplexParts& left,
                              const ComplexParts& right) const -> ComplexParts;
  [[nodiscard]] auto literalValue(std::string_view spelling) const
      -> long double;
  [[nodiscard]] auto integerValue(const ConstInt& value) const -> long double;
};

class MemoryLayout {
 public:
  explicit MemoryLayout(std::size_t bits);
  explicit MemoryLayout(const Triple& triple);
  ~MemoryLayout();

  [[nodiscard]] auto deviceProfile() const -> DeviceProfile {
    return deviceProfile_;
  }

  void setDeviceProfile(DeviceProfile profile) { deviceProfile_ = profile; }

  [[nodiscard]] auto bits() const -> std::size_t;
  [[nodiscard]] auto sizeOfSizeType() const -> std::size_t;
  [[nodiscard]] auto sizeOfPointer() const -> std::size_t;
  [[nodiscard]] auto unwindExceptionSize() const -> std::size_t;
  [[nodiscard]] auto sizeOfLong() const -> std::size_t;
  [[nodiscard]] auto sizeOfLongLong() const -> std::size_t;
  [[nodiscard]] auto sizeOfLongDouble() const -> std::size_t;
  [[nodiscard]] auto longDoubleMantissaDigits() const -> std::size_t;
  [[nodiscard]] auto sizeOfWideChar() const -> std::size_t;
  [[nodiscard]] auto isWideCharSigned() const -> bool;

  void setSizeOfPointer(std::size_t sizeOfPointer);
  void setSizeOfLong(std::size_t sizeOfLong);
  void setSizeOfLongDouble(std::size_t sizeOfLongDouble,
                           std::size_t mantissaDigits);
  void setWideCharUnderlyingType(std::size_t size, bool isSigned);
  void setDefaultNewAlignment(std::size_t defaultNewAlignment);

  [[nodiscard]] auto sizeOf(const Type* type) const
      -> std::optional<std::size_t>;

  [[nodiscard]] auto alignmentOf(const Type* type) const
      -> std::optional<std::size_t>;

  [[nodiscard]] auto variableAlignmentOf(const Type* type) const
      -> std::optional<std::size_t>;

  [[nodiscard]] auto largeArrayMinSize() const -> std::size_t;
  [[nodiscard]] auto largeArrayAlignment() const -> std::size_t;

  [[nodiscard]] auto floatingPointFormat(const Type* type) const
      -> std::optional<FloatingPointFormat>;

  [[nodiscard]] auto triple() const -> const std::string&;
  [[nodiscard]] auto targetDataLayout() const -> std::string;
  [[nodiscard]] auto arch() const -> std::string_view;
  [[nodiscard]] auto targetArch() const -> TripleArch;
  [[nodiscard]] auto isAArch64() const -> bool;
  [[nodiscard]] auto isX86_64() const -> bool;
  [[nodiscard]] auto isWebAssembly() const -> bool;
  [[nodiscard]] auto isSPIRV() const -> bool;
  [[nodiscard]] auto hasFloat16Type() const -> bool;
  [[nodiscard]] auto hasInt128Type() const -> bool;
  [[nodiscard]] auto hasFloat128Type() const -> bool;
  [[nodiscard]] auto binary128Alignment() const -> std::size_t;
  [[nodiscard]] auto isDarwin() const -> bool;
  [[nodiscard]] auto usesArmMemberPointerAbi() const -> bool;
  [[nodiscard]] auto unnamedBitFieldAlignsAggregate() const -> bool;
  [[nodiscard]] auto structorsReturnThis() const -> bool;
  [[nodiscard]] auto aliasesStructorVariants() const -> bool;
  [[nodiscard]] auto arrayCookieHasElementSize() const -> bool;
  [[nodiscard]] auto requiresUniqueTypeInfo() const -> bool;
  [[nodiscard]] auto defaultNewAlignment() const -> std::size_t;
  [[nodiscard]] auto alignedAttributeAlignment() const -> std::size_t;
  [[nodiscard]] auto maxAtomicInlineWidth() const -> std::size_t;
  [[nodiscard]] auto maxAtomicPromoteWidth() const -> std::size_t;

  /**
   * The strictest alignment a vector type may request, in bytes, or zero when
   * the target does not cap it.
   */
  [[nodiscard]] auto maxVectorAlignment() const -> std::size_t;

  [[nodiscard]] auto nullMemberObjectPointer() const -> std::int64_t;
  [[nodiscard]] auto classValueAbiKind() const -> ClassValueAbiKind;
  [[nodiscard]] auto abiPodDefinition() const -> AbiPodDefinition;
  [[nodiscard]] auto extendsPromotableIntegersAtCalls() const -> bool;
  [[nodiscard]] auto framePointerKind() const -> FramePointerKind;
  void setTriple(std::string triple);

  [[nodiscard]] auto positionIndependence() const
      -> std::optional<PositionIndependence> {
    return positionIndependence_;
  }

  void setPositionIndependence(PositionIndependence positionIndependence) {
    positionIndependence_ = positionIndependence;
  }

 private:
  std::size_t bits_ = 0;
  std::size_t sizeOfPointer_ = 0;
  std::size_t sizeOfLong_ = 0;
  std::size_t sizeOfLongLong_ = 0;
  std::size_t sizeOfLongDouble_ = 0;
  std::size_t longDoubleMantissaDigits_ = 0;
  std::size_t sizeOfWideChar_ = 4;
  bool wideCharIsSigned_ = true;
  std::size_t defaultNewAlignment_ = 16;
  std::string triple_;
  DeviceProfile deviceProfile_ = DeviceProfile::kNone;
  std::optional<PositionIndependence> positionIndependence_;
};

#undef DECLARE_METHOD
}  // namespace cxx
