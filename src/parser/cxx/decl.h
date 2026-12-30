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
#include <cxx/decl_specs.h>
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>

#include <vector>

namespace cxx {

void checkFunctionType(TranslationUnit* unit, const FunctionType* type,
                       SourceLocation location);

void checkArrayBound(TranslationUnit* unit, ArrayDeclaratorChunkAST* ast);

class Decl {
 public:
  DeclSpecs specs;
  IdDeclaratorAST* declaratorId = nullptr;
  BitfieldDeclaratorAST* bitfieldDeclarator = nullptr;
  RequiresClauseAST* trailingRequiresClause = nullptr;
  bool isPack = false;
  bool isFunctionDefinition = false;

  explicit Decl(const DeclSpecs& specs, DeclaratorAST* declarator = nullptr);

  [[nodiscard]] auto isBitField() const {
    return bitfieldDeclarator != nullptr;
  }

  [[nodiscard]] auto location() const -> SourceLocation;
  [[nodiscard]] auto nameLocation() const -> SourceLocation;
  [[nodiscard]] auto getName() const -> const Name*;
  [[nodiscard]] auto getNestedNameSpecifier() const -> NestedNameSpecifierAST*;
  [[nodiscard]] auto getScope() const -> ScopeSymbol*;

  [[nodiscard]] auto getReturnType(ScopeSymbol* currentScope) const
      -> const Type*;
};

[[nodiscard]] auto getDeclaratorId(DeclaratorAST* declarator)
    -> IdDeclaratorAST*;

[[nodiscard]] auto getFunctionPrototype(DeclaratorAST* declarator)
    -> FunctionDeclaratorChunkAST*;

[[nodiscard]] auto declared_function_prototype(FunctionSymbol* function)
    -> FunctionDeclaratorChunkAST*;

[[nodiscard]] auto declaresExplicitObjectParameter(
    ParameterDeclarationClauseAST* clause) -> bool;

[[nodiscard]] auto getParameterTypes(TranslationUnit* unit,
                                     ParameterDeclarationClauseAST* clause)
    -> std::vector<const Type*>;

[[nodiscard]] auto declaresFunction(DeclaratorAST* declarator, const Type* type)
    -> bool;

[[nodiscard]] auto getDeclaratorType(TranslationUnit* unit,
                                     DeclaratorAST* declarator,
                                     const Type* type) -> const Type*;

void checkDeclaratorType(TranslationUnit* unit, DeclaratorAST* declarator,
                         const DeclSpecs& specs, bool adjustsArrays = false);

/**
 * Applies the attributes that appertain to a type, per [dcl.type.general]/2,
 * to the type they were written on.
 */
[[nodiscard]] auto applyTypeAttributes(
    TranslationUnit* unit, List<AttributeSpecifierAST*>* attributeList,
    const Type* type, SourceLocation location, bool diagnose = true)
    -> const Type*;

[[nodiscard]] auto getGenericSelectionExpression(
    GenericSelectionExpressionAST* ast) -> ExpressionAST*;

[[nodiscard]] auto exceptionSpecifierIsNoexcept(TranslationUnit* unit,
                                                ExceptionSpecifierAST* ast)
    -> bool;

void setFunctionNoexcept(Control* control, FunctionSymbol* function,
                         bool isNoexcept);

}  // namespace cxx
