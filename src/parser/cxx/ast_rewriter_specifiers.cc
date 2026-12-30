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
#include <cxx/binder.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/decl_specs.h>
#include <cxx/dependent_types.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/substitution.h>
#include <cxx/symbols.h>
#include <cxx/template_equivalence.h>
#include <cxx/translation_unit.h>
#include <cxx/type_checker.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <format>

namespace cxx {

struct ASTRewriter::SpecifierVisitor : VisitorBase {
  TemplateDeclarationAST* templateHead = nullptr;
  DeclSpecs* declSpecs = nullptr;

  SpecifierVisitor(ASTRewriter& rewrite, TemplateDeclarationAST* templateHead,
                   DeclSpecs* declSpecs = nullptr)
      : VisitorBase{rewrite},
        templateHead(templateHead),
        declSpecs(declSpecs) {}

  [[nodiscard]] auto operator()(TypedefSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(FriendSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(ConstevalSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(ConstinitSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(ConstexprSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(InlineSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(NoreturnSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(StaticSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(ExternSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(RegisterSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(ThreadLocalSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(ThreadSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(MutableSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(VirtualSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(ExplicitSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(AutoTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(VoidTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(SizeTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(SignTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(BuiltinTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(UnaryBuiltinTypeSpecifierAST* ast)
      -> SpecifierAST*;

  [[nodiscard]] auto operator()(BinaryBuiltinTypeSpecifierAST* ast)
      -> SpecifierAST*;

  [[nodiscard]] auto operator()(IntegralTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(FloatingPointTypeSpecifierAST* ast)
      -> SpecifierAST*;

  [[nodiscard]] auto operator()(ComplexTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(NamedTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(AtomicTypeSpecifierAST* ast) -> SpecifierAST*;
  [[nodiscard]] auto operator()(BitIntTypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(PackIndexTypeSpecifierAST* ast)
      -> SpecifierAST*;

  [[nodiscard]] auto operator()(UnderlyingTypeSpecifierAST* ast)
      -> SpecifierAST*;

  [[nodiscard]] auto operator()(ElaboratedTypeSpecifierAST* ast)
      -> SpecifierAST*;

  [[nodiscard]] auto operator()(DecltypeAutoSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(DecltypeSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(PlaceholderTypeSpecifierAST* ast)
      -> SpecifierAST*;

  [[nodiscard]] auto operator()(ConstQualifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(VolatileQualifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(AtomicQualifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(RestrictQualifierAST* ast) -> SpecifierAST*;
  [[nodiscard]] auto operator()(NullabilityQualifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(OpaqueEnumSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(EnumSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(ClassSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(TypenameSpecifierAST* ast) -> SpecifierAST*;

  [[nodiscard]] auto operator()(SplicerTypeSpecifierAST* ast) -> SpecifierAST*;

 private:
  [[nodiscard]] auto instantiateClassDeclaration(
      ElaboratedTypeSpecifierAST* pattern, ElaboratedTypeSpecifierAST* copy)
      -> bool;

  [[nodiscard]] auto bindsNothingAtDefinition(
      ElaboratedTypeSpecifierAST* pattern) const -> bool;

  struct ClassDefinition {
    enum class Publication { None, Scope, Specialization };

    ClassSymbol* symbol;
    bool completeNow;
    Publication publication = Publication::None;
  };

  [[nodiscard]] auto declareClassDefinition(ClassSpecifierAST* ast,
                                            ClassSpecifierAST* copy)
      -> ClassDefinition;

  void initializeClassDefinition(ClassSpecifierAST* ast,
                                 ClassSpecifierAST* copy);

  void publishClassDefinition(ClassSpecifierAST* ast, ClassSpecifierAST* copy,
                              ClassDefinition::Publication publication);

  void rewriteBaseSpecifiers(ClassSpecifierAST* ast, ClassSpecifierAST* copy,
                             ClassSymbol* classSymbol);

  void appendBaseSpecifier(ListAppender<BaseSpecifierAST>& append,
                           BaseSpecifierAST* value, ClassSymbol* classSymbol);

  void rewriteClassBody(ClassSpecifierAST* ast, ClassSpecifierAST* copy);

  [[nodiscard]] auto namesMissingMemberType(NamedTypeSpecifierAST* ast) const
      -> bool;

  [[nodiscard]] auto registerRewrittenSpecialization(ClassSpecifierAST* ast,
                                                     ClassSpecifierAST* copy,
                                                     ClassSymbol* classSymbol)
      -> bool;
};

auto ASTRewriter::needsEnclosingClassLookup(Symbol* symbol) const -> bool {
  if (!symbol) return true;
  auto type = symbol->type();
  if (!type) return true;
  if (type_cast<UnresolvedNameType>(type)) return true;
  return isDependent(unit_, type);
}

auto ASTRewriter::resolvedInEnclosingClasses(
    UnqualifiedIdAST* unqualifiedId) const -> Symbol* {
  auto nameId = ast_cast<NameIdAST>(unqualifiedId);
  if (!nameId) return nullptr;

  for (auto scope = binder_.scope(); scope; scope = scope->parent()) {
    if (!symbol_cast<ClassSymbol>(scope)) continue;

    auto found = qualifiedLookupType(scope, nameId->identifier);

    if (found && !needsEnclosingClassLookup(found)) return found;
  }

  return nullptr;
}

struct ASTRewriter::AttributeSpecifierVisitor : VisitorBase {
  [[nodiscard]] auto operator()(CxxAttributeAST* ast) -> AttributeSpecifierAST*;

  [[nodiscard]] auto operator()(GccAttributeAST* ast) -> AttributeSpecifierAST*;

  [[nodiscard]] auto operator()(AlignasAttributeAST* ast)
      -> AttributeSpecifierAST*;

  [[nodiscard]] auto operator()(AlignasTypeAttributeAST* ast)
      -> AttributeSpecifierAST*;

  [[nodiscard]] auto operator()(AsmAttributeAST* ast) -> AttributeSpecifierAST*;
};

struct ASTRewriter::AttributeTokenVisitor : VisitorBase {
  [[nodiscard]] auto operator()(ScopedAttributeTokenAST* ast)
      -> AttributeTokenAST*;

  [[nodiscard]] auto operator()(SimpleAttributeTokenAST* ast)
      -> AttributeTokenAST*;
};

auto ASTRewriter::specifier(SpecifierAST* ast) -> SpecifierAST* {
  if (!ast) return {};
  return visit(SpecifierVisitor{*this, nullptr}, ast);
}

auto ASTRewriter::rewriteSpecifierList(List<SpecifierAST*>* source,
                                       DeclSpecs& specs,
                                       TemplateDeclarationAST* templateHead)
    -> List<SpecifierAST*>* {
  List<SpecifierAST*>* result = nullptr;
  ListAppender<SpecifierAST> append{arena(), result};
  for (auto node : ListView{source}) {
    auto value = visit(SpecifierVisitor{*this, templateHead, &specs}, node);
    append(value);
    specs.accept(value);
  }
  specs.finish();
  return result;
}

auto ASTRewriter::attributeSpecifier(AttributeSpecifierAST* ast)
    -> AttributeSpecifierAST* {
  if (!ast) return {};
  return visit(AttributeSpecifierVisitor{*this}, ast);
}

auto ASTRewriter::attributeSpecifierList(List<AttributeSpecifierAST*>* source)
    -> List<AttributeSpecifierAST*>* {
  List<AttributeSpecifierAST*>* result = nullptr;
  ListAppender<AttributeSpecifierAST> append{arena(), result};
  for (auto node : ListView{source}) {
    if (expandAlignmentSpecifier(node, append)) continue;
    append(attributeSpecifier(node));
  }
  return result;
}

auto ASTRewriter::expandAlignmentSpecifier(
    AttributeSpecifierAST* ast, ListAppender<AttributeSpecifierAST>& append)
    -> bool {
  AST* pattern = nullptr;
  SourceLocation ellipsisLoc;
  if (auto alignas_ = ast_cast<AlignasAttributeAST>(ast);
      alignas_ && alignas_->isPack) {
    pattern = alignas_->expression;
    ellipsisLoc = alignas_->ellipsisLoc;
  } else if (auto alignas_ = ast_cast<AlignasTypeAttributeAST>(ast);
             alignas_ && alignas_->isPack) {
    pattern = alignas_->typeId;
    ellipsisLoc = alignas_->ellipsisLoc;
  }
  if (!pattern || !findReferencedParameterPack(pattern)) return false;

  return forEachPackElement(pattern, ellipsisLoc, [&] {
    auto element = attributeSpecifier(ast);
    if (auto alignas_ = ast_cast<AlignasAttributeAST>(element)) {
      alignas_->ellipsisLoc = {};
      alignas_->isPack = false;
    } else if (auto alignas_ = ast_cast<AlignasTypeAttributeAST>(element)) {
      alignas_->ellipsisLoc = {};
      alignas_->isPack = false;
    }
    append(element);
  });
}

auto ASTRewriter::attributeToken(AttributeTokenAST* ast) -> AttributeTokenAST* {
  if (!ast) return {};
  return visit(AttributeTokenVisitor{*this}, ast);
}

auto ASTRewriter::baseSpecifier(BaseSpecifierAST* ast) -> BaseSpecifierAST* {
  if (!ast) return {};

  auto copy = BaseSpecifierAST::create(arena());

  copy->attributeList = attributeSpecifierList(ast->attributeList);

  copy->virtualOrAccessLoc = ast->virtualOrAccessLoc;
  copy->otherVirtualOrAccessLoc = ast->otherVirtualOrAccessLoc;
  copy->nestedNameSpecifier = nestedNameSpecifier(ast->nestedNameSpecifier);
  copy->templateLoc = ast->templateLoc;
  copy->unqualifiedId = unqualifiedId(ast->unqualifiedId);
  copy->ellipsisLoc = ast->ellipsisLoc;
  copy->isTemplateIntroduced = ast->isTemplateIntroduced;
  copy->isVirtual = ast->isVirtual;
  copy->isVariadic = ast->isVariadic;
  copy->accessSpecifier = ast->accessSpecifier;

  auto setResolvedBase = [&](Symbol* resolved) {
    if (auto typeAlias = symbol_cast<TypeAliasSymbol>(resolved)) {
      if (auto classType = unqualified_cast<ClassType>(typeAlias->type()))
        resolved = classType->symbol();
    }
    auto baseClass = symbol_cast<ClassSymbol>(resolved);
    if (!baseClass) return false;

    if (!ast->symbol || ast->symbol->symbol() != baseClass)
      binder_.checkBaseClass(copy, baseClass);
    binder_.declareBaseClass(copy, baseClass);
    return true;
  };

  if (ast->symbol) {
    if (auto resolved =
            substitutedTemplateParameterClass(ast->symbol->symbol());
        setResolvedBase(resolved))
      return copy;
  }

  const auto checkTemplates = binder_.translationUnit()->config().checkTypes;

  const bool hasResolvedNNS =
      copy->nestedNameSpecifier && copy->nestedNameSpecifier->symbol;

  const bool isTemplateId =
      ast_cast<SimpleTemplateIdAST>(copy->unqualifiedId) != nullptr;

  Symbol* resolved = nullptr;
  if (hasResolvedNNS || isTemplateId) {
    resolved = binder_.resolve(copy->nestedNameSpecifier, copy->unqualifiedId,
                               checkTemplates);
  } else if (auto decltypeId = ast_cast<DecltypeIdAST>(copy->unqualifiedId)) {
    if (auto decltypeSpecifier = decltypeId->decltypeSpecifier) {
      if (auto classType = unqualified_cast<ClassType>(decltypeSpecifier->type))
        resolved = classType->symbol();
    }
  } else if (auto packIndexId = ast_cast<PackIndexIdAST>(copy->unqualifiedId)) {
    auto type = computed_specifier_type(unit_, packIndexId->typeSpecifier);
    if (auto classType = unqualified_cast<ClassType>(type))
      resolved = classType->symbol();
  }

  if (!resolved && ast->symbol) resolved = remapSymbol(ast->symbol->symbol());

  if (needsEnclosingClassLookup(resolved)) {
    if (auto found = resolvedInEnclosingClasses(copy->unqualifiedId))
      resolved = found;
  }

  if (hasResolvedNNS && resolved &&
      isDependent(unit_, ast->nestedNameSpecifier)) {
    if (auto namingClass =
            symbol_cast<ClassSymbol>(copy->nestedNameSpecifier->symbol)) {
      checkNestedNameSpecifierAccess(
          resolved, namingClass, copy->unqualifiedId->firstSourceLocation());
    }
  }

  if (!setResolvedBase(resolved) && ast->symbol) {
    auto location = ast->unqualifiedId
                        ? ast->unqualifiedId->firstSourceLocation()
                        : SourceLocation{};
    auto baseClassSym =
        control()->newBaseClassSymbol(binder_.scope(), location);
    baseClassSym->setSymbol(remapSymbol(ast->symbol->symbol()));
    baseClassSym->setName(ast->symbol->name());
    baseClassSym->setVirtual(ast->isVirtual);
    baseClassSym->setAccessSpecifier(toAccessSpecifier(
        ast->accessSpecifier, binder_.defaultAccessSpecifier()));
    copy->symbol = baseClassSym;
  }

  return copy;
}

auto ASTRewriter::enumerator(EnumeratorAST* ast, EnumeratorSymbol* previous)
    -> EnumeratorAST* {
  if (!ast) return {};

  auto copy = EnumeratorAST::create(arena());

  copy->identifierLoc = ast->identifierLoc;

  copy->attributeList = attributeSpecifierList(ast->attributeList);

  copy->equalLoc = ast->equalLoc;
  copy->expression = constantExpression(ast->expression);
  copy->identifier = ast->identifier;

  binder_.bind(copy, previous);

  if (ast->symbol && copy->symbol) addSymbolRemap(ast->symbol, copy->symbol);

  return copy;
}

auto ASTRewriter::attributeArgumentClause(AttributeArgumentClauseAST* ast)
    -> AttributeArgumentClauseAST* {
  if (!ast) return {};

  auto copy = AttributeArgumentClauseAST::create(arena());

  copy->lparenLoc = ast->lparenLoc;

  copy->expressionList =
      rewriteList(ast->expressionList, &ASTRewriter::expression);

  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::attribute(AttributeAST* ast) -> AttributeAST* {
  if (!ast) return {};

  auto copy = AttributeAST::create(arena());

  copy->attributeToken = attributeToken(ast->attributeToken);
  copy->attributeArgumentClause =
      attributeArgumentClause(ast->attributeArgumentClause);
  copy->ellipsisLoc = ast->ellipsisLoc;

  return copy;
}

auto ASTRewriter::attributeUsingPrefix(AttributeUsingPrefixAST* ast)
    -> AttributeUsingPrefixAST* {
  if (!ast) return {};

  auto copy = AttributeUsingPrefixAST::create(arena());

  copy->usingLoc = ast->usingLoc;
  copy->attributeNamespaceLoc = ast->attributeNamespaceLoc;
  copy->colonLoc = ast->colonLoc;

  return copy;
}

auto ASTRewriter::typeId(TypeIdAST* ast) -> TypeIdAST* {
  if (!ast) return {};

  auto copy = TypeIdAST::create(arena());
  const auto pendingExceptionSpecifierMark =
      this->pendingExceptionSpecifierMark();

  copy->attributeList = attributeSpecifierList(ast->attributeList);

  auto typeSpecifierListCtx = DeclSpecs{unit_};
  typeSpecifierListCtx.attributeList = copy->attributeList;
  copy->typeSpecifierList =
      rewriteSpecifierList(ast->typeSpecifierList, typeSpecifierListCtx);

  copy->declarator = declarator(ast->declarator);

  if (isPackExpansion(ast) && expandsAnActivePack(ast))
    copy->declarator->coreDeclarator =
        ast_cast<ParameterPackAST>(copy->declarator->coreDeclarator)
            ->coreDeclarator;

  if (isDependent(translationUnit(), ast->type))
    checkDeclaratorType(translationUnit(), copy->declarator,
                        typeSpecifierListCtx);

  auto declaratorDecl = Decl{typeSpecifierListCtx, copy->declarator};
  auto declaratorType = getDeclaratorType(translationUnit(), copy->declarator,
                                          typeSpecifierListCtx.type());
  copy->type = declaratorType;

  associatePendingExceptionSpecifiers(
      pendingExceptionSpecifierMark, nullptr, nullptr,
      [this, copy, baseType = typeSpecifierListCtx.type()] {
        copy->type = getDeclaratorType(unit_, copy->declarator, baseType);
      });

  return copy;
}

auto ASTRewriter::splicer(SplicerAST* ast) -> SplicerAST* {
  if (!ast) return {};

  auto copy = SplicerAST::create(arena());

  copy->lbracketLoc = ast->lbracketLoc;
  copy->colonLoc = ast->colonLoc;
  copy->ellipsisLoc = ast->ellipsisLoc;
  copy->expression = constantExpression(ast->expression);
  typeChecker().convertSplicerOperand(copy->expression);
  copy->secondColonLoc = ast->secondColonLoc;
  copy->rbracketLoc = ast->rbracketLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(TypedefSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = TypedefSpecifierAST::create(arena());

  copy->typedefLoc = ast->typedefLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(FriendSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = FriendSpecifierAST::create(arena());

  copy->friendLoc = ast->friendLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ConstevalSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ConstevalSpecifierAST::create(arena());

  copy->constevalLoc = ast->constevalLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ConstinitSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ConstinitSpecifierAST::create(arena());

  copy->constinitLoc = ast->constinitLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ConstexprSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ConstexprSpecifierAST::create(arena());

  copy->constexprLoc = ast->constexprLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(InlineSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = InlineSpecifierAST::create(arena());

  copy->inlineLoc = ast->inlineLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(NoreturnSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = NoreturnSpecifierAST::create(arena());

  copy->noreturnLoc = ast->noreturnLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(StaticSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = StaticSpecifierAST::create(arena());

  copy->staticLoc = ast->staticLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ExternSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ExternSpecifierAST::create(arena());

  copy->externLoc = ast->externLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(RegisterSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = RegisterSpecifierAST::create(arena());

  copy->registerLoc = ast->registerLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ThreadLocalSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ThreadLocalSpecifierAST::create(arena());

  copy->threadLocalLoc = ast->threadLocalLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ThreadSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ThreadSpecifierAST::create(arena());

  copy->threadLoc = ast->threadLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(MutableSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = MutableSpecifierAST::create(arena());

  copy->mutableLoc = ast->mutableLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(VirtualSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = VirtualSpecifierAST::create(arena());

  copy->virtualLoc = ast->virtualLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ExplicitSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ExplicitSpecifierAST::create(arena());

  copy->explicitLoc = ast->explicitLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->expression = rewrite.contextuallyConvertedConstantBool(ast->expression);
  rewrite.requireConstantExpression(copy->expression, "explicit-specifier");
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(AutoTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = AutoTypeSpecifierAST::create(arena());

  copy->autoLoc = ast->autoLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(VoidTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = VoidTypeSpecifierAST::create(arena());

  copy->voidLoc = ast->voidLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(SizeTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = SizeTypeSpecifierAST::create(arena());

  copy->specifierLoc = ast->specifierLoc;
  copy->specifier = ast->specifier;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(SignTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = SignTypeSpecifierAST::create(arena());

  copy->specifierLoc = ast->specifierLoc;
  copy->specifier = ast->specifier;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(BuiltinTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = BuiltinTypeSpecifierAST::create(arena());

  copy->specifierLoc = ast->specifierLoc;
  copy->specifier = ast->specifier;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(
    UnaryBuiltinTypeSpecifierAST* ast) -> SpecifierAST* {
  auto copy = UnaryBuiltinTypeSpecifierAST::create(arena());

  copy->builtinLoc = ast->builtinLoc;
  copy->builtinKind = ast->builtinKind;
  copy->lparenLoc = ast->lparenLoc;
  copy->typeId = rewrite.typeId(ast->typeId);
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(
    BinaryBuiltinTypeSpecifierAST* ast) -> SpecifierAST* {
  auto copy = BinaryBuiltinTypeSpecifierAST::create(arena());

  copy->builtinLoc = ast->builtinLoc;
  copy->builtinKind = ast->builtinKind;
  copy->lparenLoc = ast->lparenLoc;
  copy->leftTypeId = rewrite.typeId(ast->leftTypeId);
  copy->commaLoc = ast->commaLoc;
  copy->rightTypeId = rewrite.typeId(ast->rightTypeId);
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(IntegralTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = IntegralTypeSpecifierAST::create(arena());

  copy->specifierLoc = ast->specifierLoc;
  copy->specifier = ast->specifier;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(
    FloatingPointTypeSpecifierAST* ast) -> SpecifierAST* {
  auto copy = FloatingPointTypeSpecifierAST::create(arena());

  copy->specifierLoc = ast->specifierLoc;
  copy->specifier = ast->specifier;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ComplexTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ComplexTypeSpecifierAST::create(arena());

  copy->complexLoc = ast->complexLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(NamedTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = NamedTypeSpecifierAST::create(arena());

  copy->nestedNameSpecifier =
      rewrite.nestedNameSpecifier(ast->nestedNameSpecifier);
  copy->templateLoc = ast->templateLoc;
  copy->unqualifiedId = rewrite.unqualifiedId(ast->unqualifiedId);
  copy->isTemplateIntroduced = ast->isTemplateIntroduced;
  if (rewrite.shouldStopSubstitution()) return copy;

  copy->symbol = ast->symbol;

  if (symbol_cast<TypeParameterSymbol>(ast->symbol) ||
      symbol_cast<ConstraintTypeParameterSymbol>(ast->symbol)) {
    if (auto substituted = rewrite.substitutedSymbol(ast->symbol)) {
      copy->symbol = substituted;
    }
  } else if (symbol_cast<TemplateTypeParameterSymbol>(ast->symbol) &&
             !ast_cast<SimpleTemplateIdAST>(ast->unqualifiedId)) {
    if (auto substituted = rewrite.substitutedSymbol(ast->symbol)) {
      copy->symbol = substituted;
      if (auto templateName = template_name_symbol(substituted))
        copy->symbol = templateName;
    }
  } else {
    const bool hasResolvedNNS =
        copy->nestedNameSpecifier && copy->nestedNameSpecifier->symbol;
    const bool isTemplateId =
        ast_cast<SimpleTemplateIdAST>(copy->unqualifiedId) != nullptr;

    Symbol* s = nullptr;
    if (hasResolvedNNS || isTemplateId) {
      s = binder()->resolve(copy->nestedNameSpecifier, copy->unqualifiedId,
                            /*checkTemplates=*/true);
    }

    if (s) {
      copy->symbol = s;
    } else if (isTemplateId &&
               symbol_cast<TemplateTypeParameterSymbol>(ast->symbol)) {
      copy->symbol = nullptr;
    } else {
      copy->symbol = rewrite.remapTypeName(ast->symbol);
    }

    if (rewrite.needsEnclosingClassLookup(copy->symbol)) {
      if (auto resolved =
              rewrite.resolvedInEnclosingClasses(copy->unqualifiedId))
        copy->symbol = resolved;
    }

    if (namesMissingMemberType(copy)) {
      rewrite.error(
          copy->unqualifiedId->firstSourceLocation(),
          std::format(
              "no type named '{}' in '{}'",
              to_diag_string(get_name(control(), copy->unqualifiedId)),
              to_diag_string(copy->nestedNameSpecifier->symbol->type())));
    }
  }

  if (auto written = rewrite.writtenTypeArgumentSpecifierFor(ast->symbol)) {
    if (symbol_cast<TemplateTypeParameterSymbol>(ast->symbol))
      copy->symbol = written->symbol;
    copy->nestedNameSpecifier = written->nestedNameSpecifier;
    copy->unqualifiedId = written->unqualifiedId;
    copy->isTemplateIntroduced = written->isTemplateIntroduced;
  }

  return copy;
}

auto ASTRewriter::SpecifierVisitor::namesMissingMemberType(
    NamedTypeSpecifierAST* ast) const -> bool {
  if (ast->symbol) return false;
  if (!ast->nestedNameSpecifier || !ast->nestedNameSpecifier->symbol)
    return false;
  return !isDependent(rewrite.unit_, ast->nestedNameSpecifier);
}

auto ASTRewriter::SpecifierVisitor::operator()(AtomicTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = AtomicTypeSpecifierAST::create(arena());

  copy->atomicLoc = ast->atomicLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->typeId = rewrite.typeId(ast->typeId);
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(BitIntTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = BitIntTypeSpecifierAST::create(arena());

  copy->bitintLoc = ast->bitintLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->sizeExpression = rewrite.constantExpression(ast->sizeExpression);
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(PackIndexTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto index = rewrite.constantExpression(ast->indexExpression);
  auto pack = rewrite.findReferencedParameterPack(ast->packSpecifier);
  if (auto position =
          rewrite.selectPackElement(pack, index, ast->firstSourceLocation())) {
    SpecifierAST* element = nullptr;
    rewrite.expandPackElement({pack}, *position, [&] {
      element = rewrite.specifier(ast->packSpecifier);
    });
    return element;
  }

  auto copy = PackIndexTypeSpecifierAST::create(arena());
  copy->packSpecifier =
      ast_cast<NamedTypeSpecifierAST>(rewrite.specifier(ast->packSpecifier));
  copy->ellipsisLoc = ast->ellipsisLoc;
  copy->lbracketLoc = ast->lbracketLoc;
  copy->indexExpression = index;
  copy->rbracketLoc = ast->rbracketLoc;
  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(UnderlyingTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = UnderlyingTypeSpecifierAST::create(arena());

  copy->underlyingTypeLoc = ast->underlyingTypeLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->typeId = rewrite.typeId(ast->typeId);
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::bindsNothingAtDefinition(
    ElaboratedTypeSpecifierAST* pattern) const -> bool {
  if (pattern->symbol) return false;
  return !isDependent(translationUnit(), pattern->nestedNameSpecifier);
}

auto ASTRewriter::SpecifierVisitor::instantiateClassDeclaration(
    ElaboratedTypeSpecifierAST* pattern, ElaboratedTypeSpecifierAST* copy)
    -> bool {
  auto declared = pattern->declaredSymbol;
  if (!declared) return false;

  if (rewrite.pastingCheckedBody_) {
    rewrite.adoptPastedSymbol(declared);
    copy->symbol = declared;
    return true;
  }

  auto owner = declared->parent();
  auto scope = symbol_cast<ScopeSymbol>(rewrite.remapSymbol(owner));

  if (scope == owner) {
    copy->symbol = declared;
    return true;
  }

  if (!scope) return false;

  auto guard = Binder::ScopeGuard{binder()};
  binder()->setScope(scope);

  auto specs = DeclSpecs{translationUnit()};
  specs.templateHead = templateHead;
  auto name = get_lookup_name(control(), copy->unqualifiedId);
  auto candidate = qualifiedLookup(
      scope, name, [](Symbol* symbol) { return symbol->isClass(); });
  binder()->bind(copy, specs, /*isDeclaration=*/true, candidate);

  if (auto instance = copy->declaredSymbol) {
    rewrite.addSymbolRemap(declared, instance);
    instance->setInstantiationSubstitution(rewrite.depth_,
                                           rewrite.templateArguments());
  }

  return true;
}

auto ASTRewriter::SpecifierVisitor::operator()(ElaboratedTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = ElaboratedTypeSpecifierAST::create(arena());

  copy->classLoc = ast->classLoc;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  copy->nestedNameSpecifier =
      rewrite.nestedNameSpecifier(ast->nestedNameSpecifier);
  copy->templateLoc = ast->templateLoc;
  copy->unqualifiedId = rewrite.unqualifiedId(ast->unqualifiedId);
  copy->classKey = ast->classKey;
  copy->isTemplateIntroduced = ast->isTemplateIntroduced;
  copy->declaredSymbol = ast->declaredSymbol;

  if (declSpecs && declSpecs->isFriend && templateHead) {
    if (bindsNothingAtDefinition(ast)) return copy;
    binder()->bind(copy, *declSpecs, /*isDeclaration=*/true);
    return copy;
  }

  if (instantiateClassDeclaration(ast, copy)) return copy;

  const bool hasResolvedNestedNameSpecifier =
      copy->nestedNameSpecifier && copy->nestedNameSpecifier->symbol;
  const bool isTemplateId =
      ast_cast<SimpleTemplateIdAST>(copy->unqualifiedId) != nullptr;

  if (hasResolvedNestedNameSpecifier || isTemplateId) {
    if (ast->symbol || isTemplateId) {
      copy->symbol =
          binder()->resolve(copy->nestedNameSpecifier, copy->unqualifiedId,
                            /*checkTemplates=*/true);
      if (!copy->symbol) copy->symbol = rewrite.remapSymbol(ast->symbol);
    } else {
      binder()->bindDeferredElaboratedType(copy);
    }
    if (hasResolvedNestedNameSpecifier && copy->symbol &&
        isDependent(translationUnit(), ast->nestedNameSpecifier)) {
      if (auto namingClass =
              symbol_cast<ClassSymbol>(copy->nestedNameSpecifier->symbol)) {
        rewrite.checkNestedNameSpecifierAccess(
            copy->symbol, namingClass,
            copy->unqualifiedId->firstSourceLocation());
      }
    }
  } else {
    copy->symbol = rewrite.remapSymbol(ast->symbol);
  }

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(DecltypeAutoSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = DecltypeAutoSpecifierAST::create(arena());

  copy->decltypeLoc = ast->decltypeLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->autoLoc = ast->autoLoc;
  copy->rparenLoc = ast->rparenLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(DecltypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = DecltypeSpecifierAST::create(arena());

  copy->decltypeLoc = ast->decltypeLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->expression = rewrite.unevaluatedExpression(ast->expression);
  copy->rparenLoc = ast->rparenLoc;

  if (copy->expression) {
    rewrite.binder().bind(copy);
  }
  if (!copy->type) {
    copy->type = ast->type;
  }

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(PlaceholderTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = PlaceholderTypeSpecifierAST::create(arena());

  copy->typeConstraint = rewrite.typeConstraint(ast->typeConstraint);
  copy->specifier = rewrite.specifier(ast->specifier);

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ConstQualifierAST* ast)
    -> SpecifierAST* {
  auto copy = ConstQualifierAST::create(arena());

  copy->constLoc = ast->constLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(VolatileQualifierAST* ast)
    -> SpecifierAST* {
  auto copy = VolatileQualifierAST::create(arena());

  copy->volatileLoc = ast->volatileLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(AtomicQualifierAST* ast)
    -> SpecifierAST* {
  auto copy = AtomicQualifierAST::create(arena());

  copy->atomicLoc = ast->atomicLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(RestrictQualifierAST* ast)
    -> SpecifierAST* {
  auto copy = RestrictQualifierAST::create(arena());

  copy->restrictLoc = ast->restrictLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(NullabilityQualifierAST* ast)
    -> SpecifierAST* {
  auto copy = NullabilityQualifierAST::create(arena());

  copy->nullabilityLoc = ast->nullabilityLoc;
  copy->nullability = ast->nullability;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(OpaqueEnumSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = OpaqueEnumSpecifierAST::create(arena());

  copy->declaration =
      ast_cast<OpaqueEnumDeclarationAST>(rewrite.declaration(ast->declaration));

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(EnumSpecifierAST* ast)
    -> SpecifierAST* {
  if (rewrite.pastingCheckedBody_ && ast->symbol) {
    rewrite.adoptPastedSymbol(ast->symbol);
    for (auto enumerator : ListView{ast->enumeratorList}) {
      if (enumerator->symbol) rewrite.adoptPastedSymbol(enumerator->symbol);
    }
    return ast;
  }

  auto copy = EnumSpecifierAST::create(arena());

  copy->enumLoc = ast->enumLoc;
  copy->classLoc = ast->classLoc;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);

  copy->nestedNameSpecifier =
      rewrite.nestedNameSpecifier(ast->nestedNameSpecifier);
  copy->unqualifiedId =
      ast_cast<NameIdAST>(rewrite.unqualifiedId(ast->unqualifiedId));
  copy->colonLoc = ast->colonLoc;

  auto typeSpecifierListCtx = DeclSpecs{rewrite.unit_};
  copy->typeSpecifierList = rewrite.rewriteSpecifierList(ast->typeSpecifierList,
                                                         typeSpecifierListCtx);

  copy->lbraceLoc = ast->lbraceLoc;

  auto _ = Binder::ScopeGuard{binder()};

  binder()->bind(copy, typeSpecifierListCtx);

  if (ast->symbol && copy->symbol) {
    rewrite.addSymbolRemap(ast->symbol, copy->symbol);
  }

  EnumeratorSymbol* previous = nullptr;
  ListAppender<EnumeratorAST> append{arena(), copy->enumeratorList};
  for (auto node : ListView{ast->enumeratorList}) {
    auto enumerator = rewrite.enumerator(node, previous);
    previous = enumerator->symbol;
    append(enumerator);
  }

  binder()->complete(copy);

  copy->commaLoc = ast->commaLoc;
  copy->rbraceLoc = ast->rbraceLoc;

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(ClassSpecifierAST* ast)
    -> SpecifierAST* {
  if (rewrite.pastingCheckedBody_ && ast->symbol) {
    rewrite.adoptPastedSymbol(ast->symbol);
    return ast;
  }

  auto copy = ClassSpecifierAST::create(arena());

  copy->classLoc = ast->classLoc;

  copy->attributeList = rewrite.attributeSpecifierList(ast->attributeList);
  copy->trailingAttributeList =
      rewrite.attributeSpecifierList(ast->trailingAttributeList);

  copy->nestedNameSpecifier =
      rewrite.nestedNameSpecifier(ast->nestedNameSpecifier);
  copy->unqualifiedId = rewrite.unqualifiedId(ast->unqualifiedId);
  copy->finalLoc = ast->finalLoc;
  copy->colonLoc = ast->colonLoc;

  auto _ = Binder::ScopeGuard{binder()};
  auto definition = declareClassDefinition(ast, copy);
  auto classSymbol = definition.symbol;
  copy->symbol = classSymbol;

  initializeClassDefinition(ast, copy);
  publishClassDefinition(ast, copy, definition.publication);
  rewrite.addSymbolRemap(ast->symbol, classSymbol);

  if (!definition.completeNow) {
    classSymbol->setInstantiationPattern(ast->symbol);
    copy->classKey = ast->classKey;
    copy->isFinal = ast->isFinal;
    return copy;
  }

  binder()->setScope(classSymbol);

  if (classSymbol->name()) {
    auto injected = control()->newInjectedClassNameSymbol(
        classSymbol, classSymbol->location());
    injected->setName(classSymbol->name());
    injected->setType(classSymbol->type());
    injected->setClassSymbol(classSymbol);
    classSymbol->addSymbol(injected);
  }

  {
    Binder::ClassBodyGuard classBody{
        binder(), classSymbol, defaultAccessSpecifierOfClassKey(ast->classKey)};

    rewriteBaseSpecifiers(ast, copy, classSymbol);

    copy->lbraceLoc = ast->lbraceLoc;

    rewriteClassBody(ast, copy);

    copy->rbraceLoc = ast->rbraceLoc;
    copy->classKey = ast->classKey;
    copy->isFinal = ast->isFinal;

    const bool deferExceptionSpecificationChecks =
        rewrite.hasPendingExceptionSpecifier(classSymbol);
    binder()->complete(
        copy, {.exceptionSpecifications = deferExceptionSpecificationChecks});
    if (deferExceptionSpecificationChecks)
      rewrite.pendingExceptionSpecificationClasses_.push_back(classSymbol);
  }
  return copy;
}

auto ASTRewriter::SpecifierVisitor::declareClassDefinition(
    ClassSpecifierAST* ast, ClassSpecifierAST* copy) -> ClassDefinition {
  if (auto target = std::exchange(rewrite.classInstanceToComplete_, nullptr);
      target && !target->isComplete()) {
    return {target, true};
  }

  auto primary = symbol_cast<ClassSymbol>(binder()->instantiatingSymbol());
  const auto instantiatesClassTemplate =
      !templateHead && primary && rewrite.remapSymbol(ast->symbol) == primary;
  if (instantiatesClassTemplate) {
    auto existing = symbol_cast<ClassSymbol>(primary->findSpecialization(
        translationUnit(), rewrite.templateArguments()));
    if (existing && !existing->isComplete()) {
      primary->clearPendingInstantiation(existing);
      return {existing, true};
    }
  }

  const auto className = ast->symbol->name();
  const auto completeNow = !className ||
                           ast->symbol->isExplicitSpecialization() ||
                           (!rewrite.classBodyDepth_ &&
                            (!templateHead || !ast->symbol->enclosingClass()));

  if (!instantiatesClassTemplate && copy->nestedNameSpecifier &&
      !ast_cast<SimpleTemplateIdAST>(copy->unqualifiedId)) {
    if (auto enclosingInstance =
            symbol_cast<ClassSymbol>(copy->nestedNameSpecifier->symbol)) {
      for (auto candidate :
           enclosingInstance->find(className) | views::classes) {
        if (!candidate->isComplete()) return {candidate, completeNow};
      }

      auto member =
          control()->newClassSymbol(enclosingInstance, ast->symbol->location());
      member->setName(className);
      return {member, completeNow, ClassDefinition::Publication::Scope};
    }
  }

  if (!copy->nestedNameSpecifier && className &&
      !ast_cast<SimpleTemplateIdAST>(copy->unqualifiedId)) {
    for (auto candidate :
         binder()->declaringScope()->find(className) | views::classes) {
      if (candidate->isComplete()) break;
      if (bool(candidate->templateParameters()) != bool(templateHead)) break;
      return {candidate, completeNow};
    }
  }

  auto declaringScope = binder()->declaringScope();
  if (copy->nestedNameSpecifier && copy->nestedNameSpecifier->symbol) {
    if (auto qualifiedScope =
            copy->nestedNameSpecifier->symbol->asScopeSymbol())
      declaringScope = qualifiedScope;
  }

  auto classSymbol =
      control()->newClassSymbol(declaringScope, ast->symbol->location());
  classSymbol->setName(className);

  auto publication = ClassDefinition::Publication::Scope;
  if (instantiatesClassTemplate || ast->symbol->isSpecialization())
    publication = ClassDefinition::Publication::Specialization;
  return {classSymbol, completeNow, publication};
}

void ASTRewriter::SpecifierVisitor::initializeClassDefinition(
    ClassSpecifierAST* ast, ClassSpecifierAST* copy) {
  auto classSymbol = copy->symbol;
  const auto location = ast->symbol->location();

  classSymbol->setInstantiationSubstitution(rewrite.depth_,
                                            rewrite.templateArguments());

  binder()->applyAccessSpecifier(classSymbol);
  classSymbol->setIsUnion(ast->symbol->isUnion());
  classSymbol->setFinal(ast->isFinal);
  if (!binder()->hasDependentAlignment(ast->attributeList)) {
    classSymbol->setExplicitAlignment(ast->symbol->explicitAlignment());
  } else if (auto alignment =
                 binder()->explicitAlignment(copy->attributeList, location)) {
    classSymbol->setExplicitAlignment(*alignment);
  }
  classSymbol->setPackAlignment(ast->symbol->packAlignment());
  binder()->inheritDeclarationAttributes(classSymbol, ast->symbol);
  classSymbol->setDeclaration(copy);
  classSymbol->setTemplateDeclaration(templateHead);
  if (templateHead) classSymbol->setTemplateParameters(templateHead->symbol);
}

void ASTRewriter::SpecifierVisitor::publishClassDefinition(
    ClassSpecifierAST* ast, ClassSpecifierAST* copy,
    ClassDefinition::Publication publication) {
  if (publication == ClassDefinition::Publication::None) return;

  auto classSymbol = copy->symbol;
  if (publication == ClassDefinition::Publication::Specialization) {
    auto primary = symbol_cast<ClassSymbol>(binder()->instantiatingSymbol());
    if (!templateHead && primary &&
        rewrite.remapSymbol(ast->symbol) == primary) {
      primary->addSpecialization(translationUnit(), rewrite.templateArguments(),
                                 classSymbol);
      return;
    }
    if (registerRewrittenSpecialization(ast, copy, classSymbol)) return;
  }

  classSymbol->parent()->addSymbol(classSymbol);
}

auto ASTRewriter::SpecifierVisitor::registerRewrittenSpecialization(
    ClassSpecifierAST* ast, ClassSpecifierAST* copy, ClassSymbol* classSymbol)
    -> bool {
  if (!templateHead) return false;
  if (!ast->symbol->isSpecialization()) return false;

  auto patternPrimary = ast->symbol->primaryTemplateSymbol();
  if (!patternPrimary) return false;

  auto primary = symbol_cast<ClassSymbol>(rewrite.remapSymbol(patternPrimary));
  if (!primary || primary == classSymbol) return false;

  auto primaryDeclaration = primary->templateDeclaration();
  if (!primaryDeclaration) return false;

  auto templateId = ast_cast<SimpleTemplateIdAST>(copy->unqualifiedId);
  if (!templateId) return false;

  primary->addSpecialization(translationUnit(),
                             Substitution(translationUnit(), primaryDeclaration,
                                          templateId->templateArgumentList)
                                 .templateArguments(),
                             classSymbol);
  return true;
}

void ASTRewriter::SpecifierVisitor::rewriteBaseSpecifiers(
    ClassSpecifierAST* ast, ClassSpecifierAST* copy, ClassSymbol* classSymbol) {
  std::vector<DeferredAccessCheck> baseAccessChecks;
  auto* savedDeferredAccessChecks = rewrite.deferredAccessChecks_;
  rewrite.deferredAccessChecks_ = &baseAccessChecks;

  ListAppender<BaseSpecifierAST> append{arena(), copy->baseSpecifierList};
  for (auto node : ListView{ast->baseSpecifierList}) {
    if (node->isVariadic) {
      auto pack = rewrite.findReferencedParameterPack(node->unqualifiedId);
      if (!pack && node->nestedNameSpecifier)
        pack = rewrite.findReferencedParameterPack(node->nestedNameSpecifier);
      if (!pack && node->symbol)
        pack = rewrite.parameterPackFor(node->symbol->symbol());

      if (pack) {
        rewrite.forEachPackElement(
            node, node->ellipsisLoc,
            [&] {
              auto value = rewrite.baseSpecifier(node);
              value->isVariadic = false;
              appendBaseSpecifier(append, value, classSymbol);
            },
            pack);

        continue;
      }
    }

    appendBaseSpecifier(append, rewrite.baseSpecifier(node), classSymbol);
  }

  rewrite.deferredAccessChecks_ = savedDeferredAccessChecks;
  checkDeferredAccess(translationUnit(), classSymbol, baseAccessChecks);
}

void ASTRewriter::SpecifierVisitor::appendBaseSpecifier(
    ListAppender<BaseSpecifierAST>& append, BaseSpecifierAST* value,
    ClassSymbol* classSymbol) {
  append(value);

  if (!value->symbol) return;

  classSymbol->addBaseClass(value->symbol);

  if (auto baseClass = symbol_cast<ClassSymbol>(value->symbol->symbol())) {
    translationUnit()->typeTraits().require_complete_class(baseClass);
  }
}

void ASTRewriter::SpecifierVisitor::rewriteClassBody(ClassSpecifierAST* ast,
                                                     ClassSpecifierAST* copy) {
  auto savedRestricted = rewrite.restrictedToDeclarations();
  rewrite.setRestrictedToDeclarations(true);

  const auto pendingExceptionSpecifierMark =
      rewrite.pendingExceptionSpecifierMark();
  ++rewrite.classBodyDepth_;

  const auto pendingFieldInitializerMark =
      rewrite.pendingFieldInitializerMark();

  ListAppender<DeclarationAST> append{arena(), copy->declarationList};
  for (auto node : ListView{ast->declarationList}) {
    auto value = rewrite.declaration(node);
    append(value);

    auto newDecl = value;
    auto oldDecl = node;

    while (auto newTempl = ast_cast<TemplateDeclarationAST>(newDecl)) {
      auto oldTempl = ast_cast<TemplateDeclarationAST>(oldDecl);
      newDecl = newTempl->declaration;
      oldDecl = oldTempl->declaration;
    }

    if (auto newFunc = ast_cast<FunctionDefinitionAST>(newDecl)) {
      auto oldFunc = ast_cast<FunctionDefinitionAST>(oldDecl);
      if (newFunc->symbol) {
        Symbol* oldSymbol = nullptr;
        if (oldFunc) oldSymbol = oldFunc->symbol;
        rewrite.addSymbolRemap(oldSymbol, newFunc->symbol);

        auto bodyPattern = oldFunc;
        while (bodyPattern && !bodyPattern->functionBody) {
          auto function = bodyPattern->symbol;
          if (!function || !function->hasPendingBody()) break;
          auto pattern =
              ast_cast<FunctionDefinitionAST>(function->pendingBody()->pattern);
          if (!pattern || pattern == bodyPattern) break;
          bodyPattern = pattern;
        }
        newFunc->symbol->setPendingBody(rewrite.pendingInstantiationOf(
            bodyPattern, nullptr, copy->symbol->parent()));

        bool isMemberFunctionTemplate = false;
        if (auto funcSymbol = symbol_cast<FunctionSymbol>(newFunc->symbol)) {
          if (auto templateDecl = funcSymbol->templateDeclaration()) {
            isMemberFunctionTemplate =
                templateDecl->templateParameterList != nullptr;
          }
        }
        if (!isMemberFunctionTemplate) {
          rewrite.pendingBodyCompletions_.push_back(newFunc->symbol);
        }
      }
    }
  }

  rewrite.completePendingFieldInitializers(pendingFieldInitializerMark);

  rewrite.setRestrictedToDeclarations(savedRestricted);

  rewrite.pendingOutOfClassMemberDefClasses_.push_back(ast->symbol);

  --rewrite.classBodyDepth_;

  if (rewrite.classBodyDepth_ != 0) return;

  rewrite.completePendingExceptionSpecifiers(pendingExceptionSpecifierMark);

  auto pendingExceptionSpecificationClasses =
      std::move(rewrite.pendingExceptionSpecificationClasses_);
  rewrite.pendingExceptionSpecificationClasses_.clear();
  for (auto* classSymbol : pendingExceptionSpecificationClasses)
    binder()->finalizeExceptionSpecifications(classSymbol);

  auto pendingFunctions = std::move(rewrite.pendingBodyCompletions_);
  rewrite.pendingBodyCompletions_.clear();
  for (auto* functionSymbol : pendingFunctions) {
    rewrite.unit_->addPendingBodyCompletion(functionSymbol);
  }

  auto pendingClasses = std::move(rewrite.pendingOutOfClassMemberDefClasses_);
  rewrite.pendingOutOfClassMemberDefClasses_.clear();
  for (auto* patternClass : pendingClasses) {
    auto instanceClass =
        symbol_cast<ClassSymbol>(rewrite.remapSymbol(patternClass));
    rewrite.instantiateOutOfClassMemberDefinitions(patternClass, instanceClass);
  }
}

auto ASTRewriter::SpecifierVisitor::operator()(TypenameSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = TypenameSpecifierAST::create(arena());

  copy->typenameLoc = ast->typenameLoc;
  copy->nestedNameSpecifier =
      rewrite.nestedNameSpecifier(ast->nestedNameSpecifier);
  copy->templateLoc = ast->templateLoc;
  copy->unqualifiedId = rewrite.unqualifiedId(ast->unqualifiedId);
  copy->isTemplateIntroduced = ast->isTemplateIntroduced;

  binder()->bind(copy);

  return copy;
}

auto ASTRewriter::SpecifierVisitor::operator()(SplicerTypeSpecifierAST* ast)
    -> SpecifierAST* {
  auto copy = SplicerTypeSpecifierAST::create(arena());

  copy->typenameLoc = ast->typenameLoc;
  copy->splicer = rewrite.splicer(ast->splicer);

  return copy;
}

auto ASTRewriter::AttributeSpecifierVisitor::operator()(CxxAttributeAST* ast)
    -> AttributeSpecifierAST* {
  auto copy = CxxAttributeAST::create(arena());

  copy->lbracketLoc = ast->lbracketLoc;
  copy->lbracket2Loc = ast->lbracket2Loc;
  copy->attributeUsingPrefix =
      rewrite.attributeUsingPrefix(ast->attributeUsingPrefix);

  copy->attributeList =
      rewrite.rewriteList(ast->attributeList, &ASTRewriter::attribute);

  copy->rbracketLoc = ast->rbracketLoc;
  copy->rbracket2Loc = ast->rbracket2Loc;

  return copy;
}

auto ASTRewriter::AttributeSpecifierVisitor::operator()(GccAttributeAST* ast)
    -> AttributeSpecifierAST* {
  auto copy = GccAttributeAST::create(arena());

  copy->attributeLoc = ast->attributeLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->lparen2Loc = ast->lparen2Loc;

  copy->attributeList =
      rewrite.rewriteList(ast->attributeList, &ASTRewriter::attribute);

  copy->rparenLoc = ast->rparenLoc;
  copy->rparen2Loc = ast->rparen2Loc;

  return copy;
}

auto ASTRewriter::AttributeSpecifierVisitor::operator()(
    AlignasAttributeAST* ast) -> AttributeSpecifierAST* {
  auto copy = AlignasAttributeAST::create(arena());

  copy->alignasLoc = ast->alignasLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->expression = rewrite.constantValueExpression(ast->expression);
  copy->ellipsisLoc = ast->ellipsisLoc;
  copy->rparenLoc = ast->rparenLoc;
  copy->isPack = ast->isPack;

  return copy;
}

auto ASTRewriter::AttributeSpecifierVisitor::operator()(
    AlignasTypeAttributeAST* ast) -> AttributeSpecifierAST* {
  auto copy = AlignasTypeAttributeAST::create(arena());

  copy->alignasLoc = ast->alignasLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->typeId = rewrite.typeId(ast->typeId);
  copy->ellipsisLoc = ast->ellipsisLoc;
  copy->rparenLoc = ast->rparenLoc;
  copy->isPack = ast->isPack;

  return copy;
}

auto ASTRewriter::AttributeSpecifierVisitor::operator()(AsmAttributeAST* ast)
    -> AttributeSpecifierAST* {
  auto copy = AsmAttributeAST::create(arena());

  copy->asmLoc = ast->asmLoc;
  copy->lparenLoc = ast->lparenLoc;
  copy->literalLoc = ast->literalLoc;
  copy->rparenLoc = ast->rparenLoc;
  copy->literal = ast->literal;

  return copy;
}

auto ASTRewriter::AttributeTokenVisitor::operator()(
    ScopedAttributeTokenAST* ast) -> AttributeTokenAST* {
  auto copy = ScopedAttributeTokenAST::create(arena());

  copy->attributeNamespaceLoc = ast->attributeNamespaceLoc;
  copy->scopeLoc = ast->scopeLoc;
  copy->identifierLoc = ast->identifierLoc;
  copy->attributeNamespace = ast->attributeNamespace;
  copy->identifier = ast->identifier;

  return copy;
}

auto ASTRewriter::AttributeTokenVisitor::operator()(
    SimpleAttributeTokenAST* ast) -> AttributeTokenAST* {
  auto copy = SimpleAttributeTokenAST::create(arena());

  copy->identifierLoc = ast->identifierLoc;
  copy->identifier = ast->identifier;

  return copy;
}
}  // namespace cxx
