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

#include <cxx/ast_fwd.h>
#include <cxx/implicit_conversion_sequence.h>
#include <cxx/standard_conversion.h>
#include <cxx/symbols_fwd.h>
#include <cxx/token.h>
#include <cxx/type_traits.h>
#include <cxx/types_fwd.h>

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace cxx {
class Arena;
class Control;
class TranslationUnit;

struct DeductionCandidateInfo {
  bool fromDeductionGuide = false;
  bool isCopyDeductionCandidate = false;
  bool fromConstructorTemplate = false;
  bool fromInheritedConstructor = false;
};

struct Candidate {
  FunctionSymbol* symbol = nullptr;
  std::optional<ImplicitConversionSequence> objectConversion;
  std::vector<ImplicitConversionSequence> conversions;
  std::optional<ImplicitConversionSequence> resultConversion;
  bool viable = false;
  bool fromTemplate = false;
  List<TemplateArgumentAST*>* deducedTemplateArgs = nullptr;
  DeductionCandidateInfo deduction;
};

struct BuiltinOperatorConversions {
  ImplicitConversionSequence left;
  ImplicitConversionSequence right;
};

struct OverloadResult {
  Candidate* best = nullptr;
  bool ambiguous = false;
};

struct BinaryOperatorCandidate {
  FunctionSymbol* symbol = nullptr;
  ScopeSymbol* lookupScope = nullptr;
  bool rewritten = false;
  bool reversed = false;
};

struct FoundCandidates {
  ScopeSymbol* lookupScope = nullptr;
  std::vector<FunctionSymbol*> functions;
};

[[nodiscard]] auto isExcludedInheritedConstructor(TypeTraits& traits,
                                                  FunctionSymbol* constructor,
                                                  ClassSymbol* classSymbol,
                                                  int argCount) -> bool;

struct ArgumentCountMismatch {
  int parameterCount;
  int argumentCount;
};

struct FailedArgumentConversion {
  const Type* source;
  const Type* destination;
  std::size_t argumentIndex;
  bool fromInitializerList = false;
  Symbol* sourceDeclaration = nullptr;
};

[[nodiscard]] auto failedArgumentConversion(ExpressionAST* argument,
                                            const Type* destination,
                                            std::size_t argumentIndex)
    -> FailedArgumentConversion;

using CandidateRejection =
    std::variant<std::string, ArgumentCountMismatch, FailedArgumentConversion>;

struct DeductionFailure;

[[nodiscard]] auto deductionFailureRejection(const DeductionFailure& failure,
                                             std::string substitutionReason)
    -> CandidateRejection;

[[nodiscard]] auto to_diag_string(const CandidateRejection& rejection,
                                  TypePrintOptions sourceOptions = {},
                                  Symbol* candidateScope = nullptr)
    -> std::string;

struct RejectedCandidate {
  FunctionSymbol* symbol = nullptr;
  CandidateRejection reason;
};

enum class ConstructorSelectionFailure {
  kNone,
  kNoViableConstructor,
  kAmbiguous,
  kExplicitInCopyInitialization,
};

struct ConstructorResult {
  std::vector<Candidate> candidates;
  std::vector<RejectedCandidate> rejected;
  Candidate* best = nullptr;
  bool ambiguous = false;
  bool fromInitializerListConstructor = false;
  ExpressionAST* initializingElement = nullptr;
  ConstructorSelectionFailure failure = ConstructorSelectionFailure::kNone;

  [[nodiscard]] auto selected() const -> FunctionSymbol* {
    if (failure != ConstructorSelectionFailure::kNone) return nullptr;
    return best ? best->symbol : nullptr;
  }

  [[nodiscard]] explicit operator bool() const { return selected() != nullptr; }
};

[[nodiscard]] auto haveSameParameterTypes(FunctionSymbol* lhs,
                                          FunctionSymbol* rhs) -> bool;
[[nodiscard]] auto haveSameEnableIfConditions(TranslationUnit* unit,
                                              FunctionSymbol* lhs,
                                              FunctionSymbol* rhs) -> bool;
[[nodiscard]] auto hasConstantTrueEnableIfConditions(TranslationUnit* unit,
                                                     FunctionSymbol* function)
    -> bool;

[[nodiscard]] auto compareDeductionCandidates(const DeductionCandidateInfo& lhs,
                                              const DeductionCandidateInfo& rhs)
    -> int;

[[nodiscard]] auto templateCandidateArityRejects(FunctionSymbol* pattern,
                                                 int argCount) -> bool;

struct PartialOrderingContext {
  enum class Kind {
    kFunctionType,
    kCall,
    kConversion,
  };

  Kind kind = Kind::kFunctionType;
  std::size_t callArgumentCount = 0;
  bool candidateReversed = false;
  bool otherReversed = false;

  [[nodiscard]] static auto call(std::size_t argumentCount,
                                 bool candidateReversed = false,
                                 bool otherReversed = false)
      -> PartialOrderingContext {
    return {.kind = Kind::kCall,
            .callArgumentCount = argumentCount,
            .candidateReversed = candidateReversed,
            .otherReversed = otherReversed};
  }
};

[[nodiscard]] auto compareFunctionTemplateSpecializations(
    TranslationUnit* unit, FunctionSymbol* candidate, FunctionSymbol* other,
    const PartialOrderingContext& context = {}) -> int;

[[nodiscard]] auto compareNonTemplateConstraints(TranslationUnit* unit,
                                                 FunctionSymbol* candidate,
                                                 FunctionSymbol* other) -> int;

[[nodiscard]] auto compareCandidateOrdering(
    TranslationUnit* unit, FunctionSymbol* candidate,
    bool candidateFromTemplate, FunctionSymbol* other, bool otherFromTemplate,
    bool preferNonTemplate, const PartialOrderingContext& context) -> int;

class OverloadResolution {
 public:
  [[nodiscard]] auto commonEnumerationType(const Type* left, const Type* right)
      -> const Type*;

  explicit OverloadResolution(TranslationUnit* unit);

  [[nodiscard]] auto computeImplicitConversionSequence(
      ExpressionAST* expr, const Type* targetType,
      FunctionSymbol* function = nullptr) -> ImplicitConversionSequence;

  void applyImplicitConversion(const ImplicitConversionSequence& sequence,
                               ExpressionAST*& expr);

  [[nodiscard]] auto implicitObjectArgumentConversion(FunctionSymbol* function,
                                                      ExpressionAST* object,
                                                      ScopeSymbol* lookupScope)
      -> std::expected<ImplicitConversionSequence, std::string>;

  [[nodiscard]] auto selectBestViableFunction(
      std::vector<Candidate>& candidates, bool preferNonTemplate = false)
      -> OverloadResult;
  [[nodiscard]] auto enableIfConditionsSatisfied(
      const Candidate& candidate, std::span<ExpressionAST* const> arguments)
      -> bool;

  [[nodiscard]] auto resolveConstructor(
      ClassSymbol* classSymbol, const std::vector<ExpressionAST*>& args,
      InitializationKind initializationKind =
          InitializationKind::kDirectInitialization) -> ConstructorResult;

  [[nodiscard]] auto sameClassPrvalueElement(
      ClassSymbol* classSymbol, const std::vector<ExpressionAST*>& elements)
      -> ExpressionAST*;
  [[nodiscard]] auto selectListConstructor(
      ClassSymbol* classSymbol, BracedInitListAST* bracedInitList,
      const std::vector<ExpressionAST*>& elements,
      InitializationKind initializationKind) -> ConstructorResult;

  [[nodiscard]] auto hasDefaultConstructor(ClassSymbol* classSymbol) -> bool;

  [[nodiscard]] auto findCandidates(ScopeSymbol* scope, const Name* name) const
      -> FoundCandidates;

  [[nodiscard]] auto buildCallCandidate(
      FunctionSymbol* function, const FunctionType* type,
      std::span<ExpressionAST* const> args,
      std::vector<RejectedCandidate>* rejected = nullptr)
      -> std::optional<Candidate>;

  [[nodiscard]] auto collectCandidates(Symbol* symbol) const
      -> std::vector<FunctionSymbol*>;

  [[nodiscard]] auto buildCallCandidate(FunctionSymbol* pattern,
                                        std::span<ExpressionAST* const> args,
                                        SourceLocation location = {})
      -> std::optional<Candidate>;

  [[nodiscard]] auto subscriptCandidates(
      ExpressionAST* object, std::span<ExpressionAST* const> arguments)
      -> std::vector<Candidate>;

  [[nodiscard]] auto lookupOperator(
      ScopeSymbol* scope, const Type* type, TokenKind op,
      const Type* rightType = nullptr, ExpressionAST* leftExpr = nullptr,
      ExpressionAST* rightExpr = nullptr,
      BuiltinOperatorConversions* builtinConversions = nullptr)
      -> FunctionSymbol*;

  [[nodiscard]] auto isRewriteTarget(FunctionSymbol* equalityOperator,
                                     const Type* firstOperandType) -> bool;

  [[nodiscard]] auto wasLastLookupAmbiguous() const -> bool {
    return lastLookupAmbiguous_;
  }

  [[nodiscard]] auto wasLastOperatorRewritten() const -> bool {
    return lastOperatorRewritten_;
  }

  [[nodiscard]] auto wasLastOperatorReversed() const -> bool {
    return lastOperatorReversed_;
  }

  void setAccessingScope(ScopeSymbol* accessingScope) {
    stdconv_.setAccessingScope(accessingScope);
  }

  void excludeCandidate(FunctionSymbol* function) {
    excludedCandidate_ = function;
  }

 private:
  [[nodiscard]] auto enumerationTypesOf(const Type* type)
      -> std::vector<const Type*>;

  struct DeducedCandidate {
    FunctionSymbol* specialization = nullptr;
    List<TemplateArgumentAST*>* templateArguments = nullptr;
  };

  [[nodiscard]] auto deduceTemplateCandidate(
      FunctionSymbol* pattern, std::span<ExpressionAST* const> args,
      SourceLocation location,
      FirstArgumentConversion firstArgumentConversion = {})
      -> std::expected<DeducedCandidate, CandidateRejection>;

  [[nodiscard]] auto nonMemberOperatorCandidates(
      ScopeSymbol* scope, const Name* name,
      std::span<const Type* const> operandTypes) const
      -> std::vector<FunctionSymbol*>;

  [[nodiscard]] auto isExcludedCandidate(FunctionSymbol* function) const
      -> bool;

  [[nodiscard]] auto haveSameParametersForArguments(const Candidate& lhs,
                                                    const Candidate& rhs)
      -> bool;

  [[nodiscard]] auto compareInheritedConstructors(const Candidate& lhs,
                                                  const Candidate& rhs) -> int;

  [[nodiscard]] auto implicitObjectParameterClass(FunctionSymbol* function,
                                                  const Type* objectType,
                                                  ScopeSymbol* lookupScope)
      -> const Type*;

  [[nodiscard]] auto resolveConstructor(ClassSymbol* classSymbol,
                                        const std::vector<ExpressionAST*>& args,
                                        InitializationKind initializationKind,
                                        bool initializerListConstructorsOnly)
      -> ConstructorResult;

  [[nodiscard]] auto resolveBinaryOperator(
      TokenKind op, const std::vector<BinaryOperatorCandidate>& candidates,
      const Type* leftType, const Type* rightType, bool* ambiguous,
      ExpressionAST* leftExpr, ExpressionAST* rightExpr,
      BuiltinOperatorConversions* builtinConversions) -> FunctionSymbol*;

  [[nodiscard]] auto builtinPointerOperandTypes(const Type* type,
                                                bool objectPointersOnly)
      -> std::vector<const Type*>;

  [[nodiscard]] auto builtinUnaryOperatorParameterTypes(TokenKind op,
                                                        const Type* operandType)
      -> std::vector<const Type*>;

  [[nodiscard]] auto builtinBinaryOperatorParameterTypes(TokenKind op,
                                                         const Type* leftType,
                                                         const Type* rightType)
      -> std::vector<const Type*>;

  TranslationUnit* unit_;
  TypeTraits traits;
  Control* control_;
  Arena* arena_;
  StandardConversion stdconv_;
  bool lastLookupAmbiguous_ = false;
  bool lastOperatorRewritten_ = false;
  bool lastOperatorReversed_ = false;
  FunctionSymbol* excludedCandidate_ = nullptr;
};
}  // namespace cxx
