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

#include <cxx/ast.h>
#include <cxx/ast_rewriter.h>
#include <cxx/ast_visitor.h>
#include <cxx/control.h>
#include <cxx/substitution.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/types.h>

#include <algorithm>
#include <ranges>

namespace cxx {
struct CollectReferencedParameterPacks final : ASTVisitor {
  const ASTRewriter& rewriter;
  AST* pattern = nullptr;
  std::vector<ParameterPackSymbol*> packs;

  CollectReferencedParameterPacks(const ASTRewriter& r, AST* pattern)
      : rewriter(r), pattern(pattern) {}

  void add(ParameterPackSymbol* pack) {
    if (!pack) return;
    if (std::ranges::find(packs, pack) == packs.end()) packs.push_back(pack);
  }

  void visit(IdExpressionAST* ast) override {
    if (auto pack = rewriter.declarationPackFor(ast->symbol)) {
      add(pack);
    }

    if (auto pack = rewriter.parameterPackFor(ast->symbol)) {
      add(pack);
    }

    if (ast->unqualifiedId) accept(ast->unqualifiedId);
    if (ast->nestedNameSpecifier) accept(ast->nestedNameSpecifier);
  }

  void visit(NamedTypeSpecifierAST* ast) override {
    if (auto pack = rewriter.parameterPackFor(ast->symbol)) {
      add(pack);
    }

    if (ast->nestedNameSpecifier) accept(ast->nestedNameSpecifier);
    if (ast->unqualifiedId) accept(ast->unqualifiedId);
  }

  void visit(SimpleNestedNameSpecifierAST* ast) override {
    if (auto pack = rewriter.parameterPackFor(ast->symbol)) {
      add(pack);
    }

    if (ast->nestedNameSpecifier) accept(ast->nestedNameSpecifier);
  }

  void visit(TemplateNestedNameSpecifierAST* ast) override {
    if (ast->templateId) accept(ast->templateId);
    if (ast->nestedNameSpecifier) accept(ast->nestedNameSpecifier);
  }

  void visit(PackExpansionExpressionAST*) override {}

  void visit(PackIndexExpressionAST* ast) override {
    if (ast == pattern) {
      ASTVisitor::visit(ast);
      return;
    }
    if (ast->indexExpression) accept(ast->indexExpression);
  }

  void visit(PackIndexTypeSpecifierAST* ast) override {
    if (ast->indexExpression) accept(ast->indexExpression);
  }

  void visit(TypeIdAST* ast) override {
    if (ast != pattern && isPackExpansion(ast)) return;
    ASTVisitor::visit(ast);
  }
};

struct FindUnresolvedParameterPack final : ASTVisitor {
  const ASTRewriter& rewriter;
  bool found = false;

  explicit FindUnresolvedParameterPack(const ASTRewriter& r) : rewriter(r) {}

  auto preVisit(AST*) -> bool override { return !found; }

  void checkParameter(Symbol* symbol) {
    if (!symbol || found) return;
    if (rewriter.declarationPackFor(symbol)) return;
    auto info = template_parameter_info(symbol);
    if (!info || !info->isPack) return;
    if (!rewriter.templateArgumentAt(info->depth, info->index)) found = true;
  }

  void visit(NamedTypeSpecifierAST* ast) override {
    checkParameter(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(SimpleNestedNameSpecifierAST* ast) override {
    checkParameter(ast->symbol);
    ASTVisitor::visit(ast);
  }

  void visit(IdExpressionAST* ast) override {
    checkParameter(ast->symbol);
    ASTVisitor::visit(ast);
  }
};

auto ASTRewriter::hasUnresolvedParameterPack(AST* ast) const -> bool {
  if (!ast) return false;
  FindUnresolvedParameterPack scan{*this};
  scan.accept(ast);
  return scan.found;
}

auto ASTRewriter::templateArgumentAt(int depth, int index) const
    -> const TemplateArgument* {
  auto arguments = &templateArguments_;

  if (depth != depth_) {
    auto it = enclosingTemplateArguments_.find(depth);
    if (it == enclosingTemplateArguments_.end()) return nullptr;
    arguments = &it->second;
  }

  if (index < 0 || index >= static_cast<int>(arguments->size())) return nullptr;
  return &(*arguments)[index];
}

void ASTRewriter::addEnclosingTemplateArguments(
    int depth, std::vector<TemplateArgument> arguments) {
  if (depth == depth_ || arguments.empty()) return;
  enclosingTemplateArguments_.insert_or_assign(depth, std::move(arguments));
}

ASTRewriter::TemplateLevelGuard::TemplateLevelGuard(
    ASTRewriter& rewrite, int depth, std::vector<TemplateArgument> arguments)
    : rewrite_(rewrite),
      depth_(std::exchange(rewrite.depth_, depth)),
      arguments_(
          std::exchange(rewrite.templateArguments_, std::move(arguments))),
      writtenArguments_(
          std::exchange(rewrite.writtenTemplateArgumentList_, nullptr)) {
  rewrite_.addEnclosingTemplateArguments(depth_, arguments_);
}

ASTRewriter::TemplateLevelGuard::~TemplateLevelGuard() {
  rewrite_.enclosingTemplateArguments_.erase(depth_);
  rewrite_.depth_ = depth_;
  rewrite_.templateArguments_ = std::move(arguments_);
  rewrite_.writtenTemplateArgumentList_ = writtenArguments_;
}

void ASTRewriter::inheritEnclosingTemplateArguments(Symbol* symbol) {
  for (auto scope = symbol; scope; scope = scope->parent()) {
    auto classSymbol = symbol_cast<ClassSymbol>(scope);
    if (!classSymbol) continue;

    const auto depth = classSymbol->instantiationSubstitutionDepth();
    if (depth < 0) continue;

    addEnclosingTemplateArguments(
        depth, classSymbol->instantiationSubstitutionArguments());
  }
}

auto ASTRewriter::templateArgumentFor(Symbol* templateParameter) const
    -> const TemplateArgument* {
  auto info = template_parameter_info(templateParameter);
  if (!info) return nullptr;
  return templateArgumentAt(info->depth, info->index);
}

auto ASTRewriter::writtenTypeArgumentSpecifierFor(
    Symbol* templateParameter) const -> NamedTypeSpecifierAST* {
  if (!retainsEnclosingTemplateLevels()) return nullptr;

  auto info = template_parameter_info(templateParameter);
  if (!info || info->isPack || info->depth != depth_ || info->index < 0) {
    return nullptr;
  }

  int index = 0;
  for (auto argument : ListView{writtenTemplateArgumentList_}) {
    if (index++ != info->index) continue;

    auto typeArgument = ast_cast<TypeTemplateArgumentAST>(argument);
    if (!typeArgument || !typeArgument->typeId) return nullptr;

    auto typeId = typeArgument->typeId;
    if (typeId->declarator) return nullptr;
    if (!typeId->typeSpecifierList || typeId->typeSpecifierList->next)
      return nullptr;

    auto named =
        ast_cast<NamedTypeSpecifierAST>(typeId->typeSpecifierList->value);
    if (!named) return nullptr;
    if (!symbol_cast<TemplateTypeParameterSymbol>(templateParameter) &&
        !ast_cast<SimpleTemplateIdAST>(named->unqualifiedId))
      return nullptr;
    return named->clone(arena());
  }

  return nullptr;
}

auto ASTRewriter::substitutedSymbol(Symbol* templateParameter) const
    -> Symbol* {
  auto argument = templateArgumentFor(templateParameter);
  if (!argument) return nullptr;

  auto symbol = std::get_if<Symbol*>(argument);
  if (!symbol) return nullptr;

  if (auto pack = symbol_cast<ParameterPackSymbol>(*symbol))
    return packElementAt(pack);

  return *symbol;
}

auto ASTRewriter::parameterPackAt(int depth, int index, bool isPack) const
    -> ParameterPackSymbol* {
  if (!isPack) return nullptr;
  auto argument = templateArgumentAt(depth, index);
  if (!argument) return nullptr;
  auto sym = std::get_if<Symbol*>(argument);
  if (!sym) return nullptr;
  return symbol_cast<ParameterPackSymbol>(*sym);
}

auto ASTRewriter::parameterPackFor(Symbol* symbol) const
    -> ParameterPackSymbol* {
  auto info = template_parameter_info(symbol);
  if (!info) return nullptr;
  return parameterPackAt(info->depth, info->index, info->isPack);
}

auto ASTRewriter::declarationPackFor(Symbol* symbol) const
    -> ParameterPackSymbol* {
  if (!symbol) return nullptr;
  auto it = declarationPacks_.find(symbol);
  if (it == declarationPacks_.end()) return nullptr;
  return it->second;
}

auto ASTRewriter::packElementAt(ParameterPackSymbol* pack) const -> Symbol* {
  if (!pack) return nullptr;

  auto index = [&]() -> std::optional<int> {
    for (const auto& expansion : activeExpansions_ | std::views::reverse) {
      if (std::ranges::find(expansion.packs, pack) != expansion.packs.end())
        return expansion.index;
    }
    return elementIndex_;
  }();

  if (!index.has_value()) return nullptr;
  if (*index >= static_cast<int>(pack->elements().size())) return nullptr;
  return pack->elements()[*index];
}

auto ASTRewriter::substitutedTemplateParameterClass(Symbol* symbol) const
    -> Symbol* {
  auto typeParam = symbol_cast<TypeParameterSymbol>(symbol);
  if (!typeParam) return nullptr;

  auto resolved = substitutedSymbol(typeParam);
  if (!resolved) return nullptr;

  if (auto alias = symbol_cast<TypeAliasSymbol>(resolved)) {
    if (auto classType = unqualified_cast<ClassType>(alias->type())) {
      resolved = classType->symbol();
    }
  }

  if (resolved->isClass()) return resolved;

  return nullptr;
}

auto ASTRewriter::referencedParameterPacks(AST* ast) const
    -> std::vector<ParameterPackSymbol*> {
  CollectReferencedParameterPacks collector{*this, ast};
  collector.accept(ast);
  return collector.packs;
}

auto ASTRewriter::findReferencedParameterPack(AST* ast) const
    -> ParameterPackSymbol* {
  if (hasUnresolvedParameterPack(ast)) return nullptr;
  auto packs = referencedParameterPacks(ast);
  if (packs.empty()) return nullptr;
  return packs.front();
}

auto ASTRewriter::expandedPacksOf(AST* pattern,
                                  ParameterPackSymbol* additionalPack) const
    -> std::vector<ParameterPackSymbol*> {
  auto packs = referencedParameterPacks(pattern);
  if (additionalPack &&
      std::ranges::find(packs, additionalPack) == packs.end()) {
    packs.push_back(additionalPack);
  }
  return packs;
}

auto ASTRewriter::isBeingExpanded(ParameterPackSymbol* pack) const -> bool {
  if (!pack) return false;
  for (const auto& expansion : activeExpansions_) {
    if (std::ranges::find(expansion.packs, pack) != expansion.packs.end())
      return true;
  }
  return false;
}

auto ASTRewriter::expandsAnActivePack(AST* pattern) const -> bool {
  for (auto pack : referencedParameterPacks(pattern)) {
    if (isBeingExpanded(pack)) return true;
  }
  return false;
}

auto ASTRewriter::packExpansionSize(AST* pattern, SourceLocation expansionLoc,
                                    ParameterPackSymbol* additionalPack)
    -> std::optional<int> {
  if (hasUnresolvedParameterPack(pattern)) return std::nullopt;
  auto packs = referencedParameterPacks(pattern);
  if (additionalPack &&
      std::ranges::find(packs, additionalPack) == packs.end()) {
    packs.push_back(additionalPack);
  }
  if (packs.empty()) return std::nullopt;

  const auto size = static_cast<int>(packs.front()->elements().size());
  for (auto pack : packs | std::views::drop(1)) {
    if (static_cast<int>(pack->elements().size()) == size) continue;
    error(expansionLoc,
          "pack expansion contains parameter packs of different lengths");
    return 0;
  }
  return size;
}

auto ASTRewriter::packReferencedBy(List<SpecifierAST*>* specifiers) const
    -> ParameterPackSymbol* {
  for (auto specifier : ListView{specifiers}) {
    if (auto pack = findReferencedParameterPack(specifier)) return pack;
  }
  return nullptr;
}

auto ASTRewriter::expandedParameterPack(TypeIdAST* typeId) const
    -> ParameterPackSymbol* {
  if (!isPackExpansion(typeId)) return nullptr;
  return packReferencedBy(typeId->typeSpecifierList);
}

auto ASTRewriter::expandedFunctionParameterPack(
    ParameterDeclarationAST* parameter) const -> ParameterPackSymbol* {
  if (!parameter->isPack) return nullptr;
  return findReferencedParameterPack(parameter);
}

auto ASTRewriter::emptyFoldIdentity(TokenKind op) -> ExpressionAST* {
  if (op == TokenKind::T_AMP_AMP) {
    return BoolLiteralExpressionAST::create(
        arena(), true, ValueCategory::kPrValue, control()->getBoolType());
  }

  if (op == TokenKind::T_BAR_BAR) {
    return BoolLiteralExpressionAST::create(
        arena(), false, ValueCategory::kPrValue, control()->getBoolType());
  }

  if (op == TokenKind::T_COMMA) {
    auto specifier =
        BuiltinTypeSpecifierAST::create(arena(), TokenKind::T_VOID);
    return TypeConstructionAST::create(arena(), specifier, nullptr, nullptr,
                                       ValueCategory::kPrValue,
                                       control()->getVoidType());
  }

  return nullptr;
}
}  // namespace cxx
