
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
#include <cxx/attributes.h>
#include <cxx/symbols_fwd.h>
#include <cxx/token_fwd.h>
#include <cxx/types_fwd.h>

#include <functional>
#include <variant>
#include <vector>

namespace cxx {

class Parser;

struct ScopeCompletionContext {
  ScopeSymbol* scope = nullptr;
  ScopeSymbol* accessingScope = nullptr;
};

struct EnclosingStatements {
  bool iteration = false;
  bool switchStatement = false;

  [[nodiscard]] auto admits(TokenKind statement) const -> bool {
    switch (statement) {
      case TokenKind::T_BREAK:
        return iteration || switchStatement;
      case TokenKind::T_CONTINUE:
        return iteration;
      case TokenKind::T_CASE:
      case TokenKind::T_DEFAULT:
        return switchStatement;
      default:
        return true;
    }
  }
};

enum class CompletionPosition {
  kExpression,
  kStatement,
  kDeclaration,
  kTypeSpecifier,
  kTemplateParameter,
  kNamespaceName,
};

struct UnqualifiedCompletionContext {
  ScopeSymbol* scope = nullptr;
  CompletionPosition position = CompletionPosition::kExpression;
  EnclosingStatements enclosingStatements;
};

struct MemberCompletionContext {
  ExpressionAST* objectExpression = nullptr;
  ScopeSymbol* accessingScope = nullptr;
};

struct DesignatorCompletionContext {
  const Type* objectType = nullptr;
  ScopeSymbol* accessingScope = nullptr;
};

struct AttributeCompletionContext {
  AttributeSyntax syntax = AttributeSyntax::kCxx;
  const Identifier* attributeNamespace = nullptr;
  bool namespacesOnly = false;
};

struct ArgumentHintsContext {
  std::vector<FunctionSymbol*> candidates;
  int activeParameter = 0;
};

struct TemplateArgumentHintsContext {
  Symbol* templateSymbol = nullptr;
  int activeParameter = 0;
};

struct AttributeArgumentHintsContext {
  AttributeKind kind{};
  int activeParameter = 0;
};

using CodeCompletionContext =
    std::variant<ScopeCompletionContext, UnqualifiedCompletionContext,
                 MemberCompletionContext, DesignatorCompletionContext,
                 AttributeCompletionContext, ArgumentHintsContext,
                 TemplateArgumentHintsContext, AttributeArgumentHintsContext>;

struct CanContinueParsing {};

struct ParsingComplete {};

using ParsingState = std::variant<CanContinueParsing, ParsingComplete>;

struct ParserConfiguration {
  bool checkTypes = false;
  bool allowUnprototypedFunctions = false;
  bool exceptionsEnabled = true;
  bool rttiEnabled = true;
  bool blocksEnabled = false;
  bool endsTranslationUnit = true;
  std::function<bool()> stopParsingPredicate;
  std::function<void(const CodeCompletionContext&)> complete;
};

}  // namespace cxx
