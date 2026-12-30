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
#include <cxx/const_int.h>
#include <cxx/const_value.h>
#include <cxx/names_fwd.h>
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>

#include <optional>
#include <variant>
#include <vector>

namespace cxx {
class TranslationUnit;

struct TemplateArity {
  int minArgs = 0;
  int maxArgs = 0;
  int packCount = 0;
  bool hasParameterPack = false;

  [[nodiscard]] static auto of(TemplateDeclarationAST* templateDecl)
      -> TemplateArity;

  [[nodiscard]] static auto matches(
      TemplateDeclarationAST* templateDecl,
      List<TemplateArgumentAST*>* templateArgumentList,
      bool isFunctionTemplate = false) -> bool;
};

struct TemplateHead {
  List<TemplateParameterAST*>* parameters = nullptr;
  int depth = 0;
  ScopeSymbol* scope = nullptr;

  [[nodiscard]] static auto of(Symbol* templateSymbol)
      -> std::optional<TemplateHead>;

  [[nodiscard]] static auto of(TemplateDeclarationAST* declaration)
      -> TemplateHead;

  [[nodiscard]] auto substitute(
      TranslationUnit* unit, TypeIdAST* typeId,
      const std::vector<TemplateArgument>& arguments) const -> TypeIdAST*;

  [[nodiscard]] auto substitute(
      TranslationUnit* unit, ExpressionAST* expression,
      const std::vector<TemplateArgument>& arguments) const -> ExpressionAST*;
};

class TemplateArguments {
 public:
  explicit TemplateArguments(TranslationUnit* unit) : unit_(unit) {}

  [[nodiscard]] static auto count(
      List<TemplateArgumentAST*>* templateArgumentList) -> int;

  [[nodiscard]] static auto last(
      List<TemplateArgumentAST*>* templateArgumentList) -> TemplateArgumentAST*;

  [[nodiscard]] static auto isPackExpansion(TemplateArgumentAST* argument)
      -> bool;

  [[nodiscard]] static auto hasPackExpansion(
      List<TemplateArgumentAST*>* templateArgumentList) -> bool;

  [[nodiscard]] auto complete(Symbol* templateSymbol,
                              List<TemplateArgumentAST*>* writtenArguments)
      const -> List<TemplateArgumentAST*>*;

  [[nodiscard]] auto writtenDefault(TemplateParameterAST* parameter) const
      -> TemplateArgumentAST*;

  [[nodiscard]] auto defaultArgument(
      const TemplateHead& head, TemplateParameterAST* parameter,
      const std::vector<TemplateArgument>& argumentsSoFar) const
      -> TemplateArgumentAST*;

  [[nodiscard]] auto templateName(Symbol* templateSymbol) const
      -> TemplateArgumentAST*;

  [[nodiscard]] auto integerLiteralExpression(
      const ConstInt& value, const Type* type,
      SourceLocation location = {}) const -> ExpressionAST*;

 private:
  struct WrittenDefault;

  TranslationUnit* unit_;
};

[[nodiscard]] auto isPackParameter(TemplateParameterAST* parameter) -> bool;

[[nodiscard]] auto hasWrittenDefaultTemplateArgument(
    TemplateParameterAST* parameter) -> bool;

void recordDefaultTemplateArgument(TemplateParameterAST* parameter,
                                   TemplateParameterAST* pattern);

[[nodiscard]] auto hasDefaultTemplateArgument(TemplateParameterAST* parameter)
    -> bool;

[[nodiscard]] auto denotesTemplateName(TemplateArgumentAST* argument) -> bool;

[[nodiscard]] auto templateTemplateArgumentName(TemplateArgumentAST* argument)
    -> NamedTypeSpecifierAST*;

[[nodiscard]] auto matchesTemplateParameterKind(TemplateParameterAST* parameter,
                                                TemplateArgumentAST* argument)
    -> bool;

[[nodiscard]] auto isTemplateArgumentKindMatch(
    TemplateDeclarationAST* templateDecl,
    List<TemplateArgumentAST*>* templateArgumentList) -> bool;

[[nodiscard]] auto isPackExpansion(TypeIdAST* typeId) -> bool;

[[nodiscard]] auto injected_template_argument_list(
    TranslationUnit* unit, List<TemplateParameterAST*>* parameters)
    -> List<TemplateArgumentAST*>*;

[[nodiscard]] auto class_template_arguments(TranslationUnit* unit,
                                            ClassSymbol* classSymbol)
    -> std::vector<TemplateArgument>;

class Substitution {
 public:
  [[nodiscard]] static auto initializeTemplateParameterObject(
      TranslationUnit* unit, const Type* type, const ConstValue& value,
      SourceLocation location = {}, ScopeSymbol* scope = nullptr)
      -> VariableSymbol*;
  Substitution() = delete;
  Substitution(const Substitution&) = delete;
  Substitution(Substitution&&) = default;
  auto operator=(Substitution&&) -> Substitution& = default;

  Substitution(TranslationUnit* unit, TemplateDeclarationAST* templateDecl,
               List<TemplateArgumentAST*>* templateArgumentList,
               bool argsComplete = false, bool fillDefaults = true);

  [[nodiscard]] static auto make(
      TranslationUnit* unit, TemplateDeclarationAST* templateDecl,
      List<TemplateArgumentAST*>* templateArgumentList,
      bool argsComplete = false) -> std::optional<Substitution>;

  [[nodiscard]] static auto makePartial(
      TranslationUnit* unit, TemplateDeclarationAST* templateDecl,
      List<TemplateArgumentAST*>* templateArgumentList)
      -> std::optional<Substitution>;

  [[nodiscard]] static auto writtenTemplateArguments(
      TranslationUnit* unit, List<TemplateArgumentAST*>* templateArgumentList)
      -> std::optional<std::vector<TemplateArgument>>;

  auto templateArguments() const& -> const std::vector<TemplateArgument>& {
    return templateArguments_;
  }

  auto templateArguments() && -> std::vector<TemplateArgument> {
    return std::move(templateArguments_);
  }

  [[nodiscard]] auto substitutedNonTypeParameterType(
      NonTypeTemplateParameterAST* parameter) -> std::optional<const Type*>;

  [[nodiscard]] auto hadError() const -> bool { return hadError_; }

 private:
  Substitution(TranslationUnit* unit,
               List<TemplateArgumentAST*>* templateArgumentList);

  void doMake();

  [[nodiscard]] auto collectWrittenArguments() -> bool;

  struct NonTypeArgumentValue {
    const Type* type = nullptr;
    ExpressionAST* initializer = nullptr;
    ScopeSymbol* evaluationScope = nullptr;
    bool isConstexpr = false;
    std::optional<ConstValue> value;
  };

  using CollectedArgument = std::variant<Symbol*, NonTypeArgumentValue>;

  struct WrittenArgument {
    CollectedArgument argument;
    TemplateArgumentAST* node = nullptr;
    bool isPackExpansion = false;
  };

  [[nodiscard]] auto argumentFor(TemplateParameterAST* parameter,
                                 int index) const -> CollectedArgument;

  [[nodiscard]] auto argumentSymbol(const CollectedArgument& argument) const
      -> Symbol*;

  [[nodiscard]] auto symbolOf(const NonTypeArgumentValue& value) const
      -> Symbol*;

  [[nodiscard]] auto valueOf(VariableSymbol* variable) const
      -> NonTypeArgumentValue;

  [[nodiscard]] auto spelledInitializer(const NonTypeArgumentValue& value) const
      -> ExpressionAST*;

  [[nodiscard]] static auto isSpellableIntegerConstant(
      const NonTypeArgumentValue& value) -> bool;

  [[nodiscard]] auto checkArgumentKind(TemplateParameterAST* parameter,
                                       int index) -> bool;

  [[nodiscard]] auto normalizeNonTypeArgument(
      NonTypeTemplateParameterAST* parameter, const CollectedArgument& argument)
      -> Symbol*;

  [[nodiscard]] auto rejectsConstantTemplateParameterType(
      NonTypeTemplateParameterAST* parameter,
      const NonTypeArgumentValue& argument) -> bool;

  void convertNonTypeArgument(NonTypeArgumentValue& argument,
                              const Type* targetType);

  void bindReferenceArgument(NonTypeArgumentValue& argument,
                             const Type* targetType);

  [[nodiscard]] auto valueDependsOnParameterType(
      ExpressionAST* expression) const -> bool;

  [[nodiscard]] auto lacksConvertedValue(
      const NonTypeArgumentValue& argument) const -> bool;

  [[nodiscard]] auto templateParameterType(const Type* declaredType) const
      -> const Type*;

  [[nodiscard]] auto getDefaultTemplateArgument(TemplateParameterAST* parameter)
      -> std::optional<TemplateArgument>;

  void maybeReportInvalidConstantExpression(SourceLocation loc);
  void maybeReportDefaultArgumentSubstitutionFailure(SourceLocation loc);
  [[nodiscard]] auto hasDependentArguments() const -> bool;
  void maybeReportMalformedTemplateArgument(SourceLocation loc);
  void maybeReportMissingTemplateArgument(SourceLocation loc);

  void error(SourceLocation loc, std::string message);
  void warning(SourceLocation loc, std::string message);

  struct MakeDefaultTemplateArgument;
  struct CollectRawTemplateArgument;

 private:
  TranslationUnit* unit_ = nullptr;
  TemplateDeclarationAST* templateDecl_ = nullptr;
  List<TemplateArgumentAST*>* templateArgumentList_ = nullptr;
  std::vector<TemplateArgument> templateArguments_;
  std::vector<WrittenArgument> writtenArguments_;
  bool hadError_ = false;
  bool argsComplete_ = false;
  bool fillDefaults_ = true;
};
}  // namespace cxx
