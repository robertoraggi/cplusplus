// Generated file by: gen_ast_h.ts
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

#include <cxx/arena.h>
#include <cxx/ast_attributes.h>
#include <cxx/ast_fwd.h>
#include <cxx/ast_kind.h>
#include <cxx/ast_visitor.h>
#include <cxx/attributes.h>
#include <cxx/const_value.h>
#include <cxx/source_location.h>
#include <cxx/symbols_fwd.h>
#include <cxx/token.h>

#include <optional>
#include <ranges>

namespace cxx {

template <typename T>
class List final : public Managed {
 public:
  T value;
  List* next;

  explicit List(const T& value, List* next = nullptr)
      : value(value), next(next) {}
};

template <typename T>
class ListIterator {
 public:
  using value_type = T;
  using difference_type = std::ptrdiff_t;

  ListIterator() = default;
  explicit ListIterator(List<T>* list) : list_(list) {}

  auto operator<=>(const ListIterator&) const = default;

  auto operator*() const -> const T& { return list_->value; }

  auto operator++() -> ListIterator& {
    list_ = list_->next;
    return *this;
  }

  auto operator++(int) -> ListIterator {
    auto it = *this;
    ++*this;
    return it;
  }

 private:
  List<T>* list_{};
};

template <typename T>
class ListView : public std::ranges::view_interface<ListView<T>> {
 public:
  explicit ListView(List<T>* list) : list_(list) {}

  auto begin() const { return ListIterator<T>(list_); }
  auto end() const { return ListIterator<T>(); }

 private:
  List<T>* list_;
};

template <typename T>
ListView(List<T>*) -> ListView<T>;

class AST : public Managed {
 public:
  explicit AST(ASTKind kind) : kind_(kind) {}

  virtual ~AST();

  [[nodiscard]] auto kind() const -> ASTKind { return kind_; }

  virtual void accept(ASTVisitor* visitor) = 0;

  [[nodiscard]] virtual auto clone(Arena* arena) -> AST* = 0;
  [[nodiscard]] virtual auto firstSourceLocation() -> SourceLocation = 0;
  [[nodiscard]] virtual auto lastSourceLocation() -> SourceLocation = 0;

  [[nodiscard]] auto sourceLocationRange() -> SourceLocationRange {
    return SourceLocationRange(firstSourceLocation(), lastSourceLocation());
  }

  /**
   * Scratch space for a walk that has to number the nodes it reaches, such as
   * the archive encoder assigning references. Zero means unnumbered; a walk
   * clears what it stamped when it finishes, so the field is always zero
   * outside one. It occupies padding that already existed after the kind.
   */
  [[nodiscard]] auto internalId() const -> std::uint32_t { return internalId_; }
  void setInternalId(std::uint32_t internalId) { internalId_ = internalId; }

 private:
  ASTKind kind_;
  std::uint32_t internalId_ = 0;
};

template <typename T>
auto make_list_node(Arena* arena, T* element = nullptr) -> List<T*>* {
  auto list = new (arena) List<T*>(element);
  return list;
}

[[nodiscard]] inline auto firstSourceLocation(SourceLocation loc)
    -> SourceLocation {
  return loc;
}

template <typename T>
[[nodiscard]] inline auto firstSourceLocation(T* node) -> SourceLocation {
  return node ? node->firstSourceLocation() : SourceLocation();
}

template <typename T>
[[nodiscard]] inline auto firstSourceLocation(List<T>* nodes)
    -> SourceLocation {
  for (auto node : ListView{nodes}) {
    if (auto loc = firstSourceLocation(node)) return loc;
  }
  return {};
}

[[nodiscard]] inline auto lastSourceLocation(SourceLocation loc)
    -> SourceLocation {
  return loc ? loc.next() : SourceLocation();
}

template <typename T>
[[nodiscard]] inline auto lastSourceLocation(T* node) -> SourceLocation {
  return node ? node->lastSourceLocation() : SourceLocation();
}

template <typename T>
[[nodiscard]] inline auto lastTokenLocation(T* node) -> SourceLocation {
  auto loc = lastSourceLocation(node);
  return loc ? loc.previous() : SourceLocation();
}

template <typename T>
[[nodiscard]] inline auto lastSourceLocation(List<T>* nodes) -> SourceLocation {
  if (!nodes) return {};
  if (auto loc = lastSourceLocation(nodes->next)) return loc;
  if (auto loc = lastSourceLocation(nodes->value)) return loc;
  return {};
}

class AttributeSpecifierAST : public AST {
 public:
  using AST::AST;

  const AttributeMap* attributes = nullptr;

  [[nodiscard]] auto clone(Arena* arena) -> AttributeSpecifierAST* override = 0;
};

class AttributeTokenAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> AttributeTokenAST* override = 0;
};

class CoreDeclaratorAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> CoreDeclaratorAST* override = 0;
};

class DeclarationAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> DeclarationAST* override = 0;
};

class DeclaratorChunkAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> DeclaratorChunkAST* override = 0;
};

class DesignatorAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> DesignatorAST* override = 0;
};

class ExceptionDeclarationAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena)
      -> ExceptionDeclarationAST* override = 0;
};

class ExceptionSpecifierAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> ExceptionSpecifierAST* override = 0;
};

class ExpressionAST : public AST {
 public:
  using AST::AST;

  ValueCategory valueCategory = ValueCategory::kPrValue;
  const Type* type = nullptr;

  [[nodiscard]] auto clone(Arena* arena) -> ExpressionAST* override = 0;
};

class FunctionBodyAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> FunctionBodyAST* override = 0;
};

class GenericAssociationAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> GenericAssociationAST* override = 0;
};

class LambdaCaptureAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> LambdaCaptureAST* override = 0;
};

class MemInitializerAST : public AST {
 public:
  using AST::AST;

  Symbol* symbol = nullptr;
  FunctionSymbol* constructor = nullptr;
  ObjectInitializationInfo initialization;

  [[nodiscard]] auto clone(Arena* arena) -> MemInitializerAST* override = 0;
};

class NestedNameSpecifierAST : public AST {
 public:
  using AST::AST;

  Symbol* symbol = nullptr;

  [[nodiscard]] auto clone(Arena* arena)
      -> NestedNameSpecifierAST* override = 0;
};

class NewInitializerAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> NewInitializerAST* override = 0;
};

class PtrOperatorAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> PtrOperatorAST* override = 0;
};

class RequirementAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> RequirementAST* override = 0;
};

class SpecifierAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> SpecifierAST* override = 0;
};

class StatementAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> StatementAST* override = 0;
};

class TemplateArgumentAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> TemplateArgumentAST* override = 0;
};

class TemplateParameterAST : public AST {
 public:
  using AST::AST;

  Symbol* symbol = nullptr;
  int depth = 0;
  int index = 0;

  [[nodiscard]] auto clone(Arena* arena) -> TemplateParameterAST* override = 0;
};

class UnitAST : public AST {
 public:
  using AST::AST;

  NamespaceSymbol* symbol = nullptr;

  [[nodiscard]] auto clone(Arena* arena) -> UnitAST* override = 0;
};

class UnqualifiedIdAST : public AST {
 public:
  using AST::AST;

  [[nodiscard]] auto clone(Arena* arena) -> UnqualifiedIdAST* override = 0;
};

class TranslationUnitAST final : public UnitAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TranslationUnit;

  List<DeclarationAST*>* declarationList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TranslationUnitAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TranslationUnitAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<DeclarationAST*>* declarationList,
                                   NamespaceSymbol* symbol)
      -> TranslationUnitAST*;

 protected:
  TranslationUnitAST() : UnitAST(Kind) {}
};

class ModuleUnitAST final : public UnitAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ModuleUnit;

  GlobalModuleFragmentAST* globalModuleFragment = nullptr;
  ModuleDeclarationAST* moduleDeclaration = nullptr;
  List<DeclarationAST*>* declarationList = nullptr;
  PrivateModuleFragmentAST* privateModuleFragment = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ModuleUnitAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ModuleUnitAST*;

  [[nodiscard]] static auto create(
      Arena* arena, GlobalModuleFragmentAST* globalModuleFragment,
      ModuleDeclarationAST* moduleDeclaration,
      List<DeclarationAST*>* declarationList,
      PrivateModuleFragmentAST* privateModuleFragment, NamespaceSymbol* symbol)
      -> ModuleUnitAST*;

 protected:
  ModuleUnitAST() : UnitAST(Kind) {}
};

class SimpleDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SimpleDeclaration;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<SpecifierAST*>* declSpecifierList = nullptr;
  List<InitDeclaratorAST*>* initDeclaratorList = nullptr;
  RequiresClauseAST* requiresClause = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SimpleDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SimpleDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* declSpecifierList,
                                   List<InitDeclaratorAST*>* initDeclaratorList,
                                   RequiresClauseAST* requiresClause,
                                   SourceLocation semicolonLoc)
      -> SimpleDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* declSpecifierList,
                                   List<InitDeclaratorAST*>* initDeclaratorList,
                                   RequiresClauseAST* requiresClause)
      -> SimpleDeclarationAST*;

 protected:
  SimpleDeclarationAST() : DeclarationAST(Kind) {}
};

class AsmDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AsmDeclaration;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<AsmQualifierAST*>* asmQualifierList = nullptr;
  SourceLocation asmLoc;
  SourceLocation lparenLoc;
  SourceLocation literalLoc;
  SourceLocation colonLoc;
  List<AsmOperandAST*>* outputOperandList = nullptr;
  List<AsmOperandAST*>* inputOperandList = nullptr;
  List<AsmClobberAST*>* clobberList = nullptr;
  List<AsmGotoLabelAST*>* gotoLabelList = nullptr;
  SourceLocation rparenLoc;
  SourceLocation semicolonLoc;
  const Literal* literal = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AsmDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AsmDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      List<AsmQualifierAST*>* asmQualifierList, SourceLocation asmLoc,
      SourceLocation lparenLoc, SourceLocation literalLoc,
      SourceLocation colonLoc, List<AsmOperandAST*>* outputOperandList,
      List<AsmOperandAST*>* inputOperandList, List<AsmClobberAST*>* clobberList,
      List<AsmGotoLabelAST*>* gotoLabelList, SourceLocation rparenLoc,
      SourceLocation semicolonLoc, const Literal* literal)
      -> AsmDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<AsmQualifierAST*>* asmQualifierList,
                                   List<AsmOperandAST*>* outputOperandList,
                                   List<AsmOperandAST*>* inputOperandList,
                                   List<AsmClobberAST*>* clobberList,
                                   List<AsmGotoLabelAST*>* gotoLabelList,
                                   const Literal* literal)
      -> AsmDeclarationAST*;

 protected:
  AsmDeclarationAST() : DeclarationAST(Kind) {}
};

class NamespaceAliasDefinitionAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NamespaceAliasDefinition;

  SourceLocation namespaceLoc;
  SourceLocation identifierLoc;
  SourceLocation equalLoc;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  NameIdAST* unqualifiedId = nullptr;
  SourceLocation semicolonLoc;
  const Identifier* identifier = nullptr;
  NamespaceAliasSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> NamespaceAliasDefinitionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> NamespaceAliasDefinitionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation namespaceLoc, SourceLocation identifierLoc,
      SourceLocation equalLoc, NestedNameSpecifierAST* nestedNameSpecifier,
      NameIdAST* unqualifiedId, SourceLocation semicolonLoc,
      const Identifier* identifier, NamespaceAliasSymbol* symbol)
      -> NamespaceAliasDefinitionAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   NameIdAST* unqualifiedId,
                                   const Identifier* identifier,
                                   NamespaceAliasSymbol* symbol)
      -> NamespaceAliasDefinitionAST*;

 protected:
  NamespaceAliasDefinitionAST() : DeclarationAST(Kind) {}
};

class UsingDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::UsingDeclaration;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation usingLoc;
  List<UsingDeclaratorAST*>* usingDeclaratorList = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> UsingDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> UsingDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation usingLoc, List<UsingDeclaratorAST*>* usingDeclaratorList,
      SourceLocation semicolonLoc) -> UsingDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      List<UsingDeclaratorAST*>* usingDeclaratorList) -> UsingDeclarationAST*;

 protected:
  UsingDeclarationAST() : DeclarationAST(Kind) {}
};

class UsingEnumDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::UsingEnumDeclaration;

  SourceLocation usingLoc;
  ElaboratedTypeSpecifierAST* enumTypeSpecifier = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> UsingEnumDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> UsingEnumDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation usingLoc,
      ElaboratedTypeSpecifierAST* enumTypeSpecifier,
      SourceLocation semicolonLoc) -> UsingEnumDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ElaboratedTypeSpecifierAST* enumTypeSpecifier)
      -> UsingEnumDeclarationAST*;

 protected:
  UsingEnumDeclarationAST() : DeclarationAST(Kind) {}
};

class UsingDirectiveAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::UsingDirective;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation usingLoc;
  SourceLocation namespaceLoc;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  NameIdAST* unqualifiedId = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> UsingDirectiveAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> UsingDirectiveAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation usingLoc, SourceLocation namespaceLoc,
      NestedNameSpecifierAST* nestedNameSpecifier, NameIdAST* unqualifiedId,
      SourceLocation semicolonLoc) -> UsingDirectiveAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   NameIdAST* unqualifiedId)
      -> UsingDirectiveAST*;

 protected:
  UsingDirectiveAST() : DeclarationAST(Kind) {}
};

class StaticAssertDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::StaticAssertDeclaration;

  SourceLocation staticAssertLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation commaLoc;
  SourceLocation literalLoc;
  const Literal* literal = nullptr;
  SourceLocation rparenLoc;
  SourceLocation semicolonLoc;
  std::optional<bool> value;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> StaticAssertDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> StaticAssertDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation staticAssertLoc, SourceLocation lparenLoc,
      ExpressionAST* expression, SourceLocation commaLoc,
      SourceLocation literalLoc, const Literal* literal,
      SourceLocation rparenLoc, SourceLocation semicolonLoc,
      std::optional<bool> value) -> StaticAssertDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   const Literal* literal,
                                   std::optional<bool> value)
      -> StaticAssertDeclarationAST*;

 protected:
  StaticAssertDeclarationAST() : DeclarationAST(Kind) {}
};

class ConstevalBlockDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConstevalBlockDeclaration;

  SourceLocation constevalLoc;
  CompoundStatementAST* statement = nullptr;
  LambdaSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ConstevalBlockDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> ConstevalBlockDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation constevalLoc,
                                   CompoundStatementAST* statement,
                                   LambdaSymbol* symbol)
      -> ConstevalBlockDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   CompoundStatementAST* statement,
                                   LambdaSymbol* symbol)
      -> ConstevalBlockDeclarationAST*;

 protected:
  ConstevalBlockDeclarationAST() : DeclarationAST(Kind) {}
};

class AliasDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AliasDeclaration;

  SourceLocation usingLoc;
  SourceLocation identifierLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation equalLoc;
  List<AttributeSpecifierAST*>* gnuAttributeList = nullptr;
  TypeIdAST* typeId = nullptr;
  SourceLocation semicolonLoc;
  const Identifier* identifier = nullptr;
  TypeAliasSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AliasDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AliasDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation usingLoc, SourceLocation identifierLoc,
      List<AttributeSpecifierAST*>* attributeList, SourceLocation equalLoc,
      List<AttributeSpecifierAST*>* gnuAttributeList, TypeIdAST* typeId,
      SourceLocation semicolonLoc, const Identifier* identifier,
      TypeAliasSymbol* symbol) -> AliasDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      List<AttributeSpecifierAST*>* gnuAttributeList, TypeIdAST* typeId,
      const Identifier* identifier, TypeAliasSymbol* symbol)
      -> AliasDeclarationAST*;

 protected:
  AliasDeclarationAST() : DeclarationAST(Kind) {}
};

class OpaqueEnumDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::OpaqueEnumDeclaration;

  SourceLocation enumLoc;
  SourceLocation classLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  NameIdAST* unqualifiedId = nullptr;
  SourceLocation colonLoc;
  List<SpecifierAST*>* typeSpecifierList = nullptr;
  SourceLocation semicolonLoc;
  Symbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> OpaqueEnumDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> OpaqueEnumDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation enumLoc, SourceLocation classLoc,
      List<AttributeSpecifierAST*>* attributeList,
      NestedNameSpecifierAST* nestedNameSpecifier, NameIdAST* unqualifiedId,
      SourceLocation colonLoc, List<SpecifierAST*>* typeSpecifierList,
      SourceLocation semicolonLoc, Symbol* symbol) -> OpaqueEnumDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   NameIdAST* unqualifiedId,
                                   List<SpecifierAST*>* typeSpecifierList,
                                   Symbol* symbol) -> OpaqueEnumDeclarationAST*;

 protected:
  OpaqueEnumDeclarationAST() : DeclarationAST(Kind) {}
};

class FunctionDefinitionAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::FunctionDefinition;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<SpecifierAST*>* declSpecifierList = nullptr;
  DeclaratorAST* declarator = nullptr;
  RequiresClauseAST* requiresClause = nullptr;
  FunctionBodyAST* functionBody = nullptr;
  FunctionSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> FunctionDefinitionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> FunctionDefinitionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      List<SpecifierAST*>* declSpecifierList, DeclaratorAST* declarator,
      RequiresClauseAST* requiresClause, FunctionBodyAST* functionBody,
      FunctionSymbol* symbol) -> FunctionDefinitionAST*;

 protected:
  FunctionDefinitionAST() : DeclarationAST(Kind) {}
};

class TemplateDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TemplateDeclaration;

  SourceLocation templateLoc;
  SourceLocation lessLoc;
  List<TemplateParameterAST*>* templateParameterList = nullptr;
  SourceLocation greaterLoc;
  RequiresClauseAST* requiresClause = nullptr;
  DeclarationAST* declaration = nullptr;
  TemplateParametersSymbol* symbol = nullptr;
  int depth = 0;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TemplateDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TemplateDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation templateLoc, SourceLocation lessLoc,
      List<TemplateParameterAST*>* templateParameterList,
      SourceLocation greaterLoc, RequiresClauseAST* requiresClause,
      DeclarationAST* declaration, TemplateParametersSymbol* symbol, int depth)
      -> TemplateDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<TemplateParameterAST*>* templateParameterList,
      RequiresClauseAST* requiresClause, DeclarationAST* declaration,
      TemplateParametersSymbol* symbol, int depth) -> TemplateDeclarationAST*;

 protected:
  TemplateDeclarationAST() : DeclarationAST(Kind) {}
};

class ConceptDefinitionAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConceptDefinition;

  SourceLocation conceptLoc;
  SourceLocation identifierLoc;
  SourceLocation equalLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation semicolonLoc;
  const Identifier* identifier = nullptr;
  ConceptSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConceptDefinitionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConceptDefinitionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation conceptLoc, SourceLocation identifierLoc,
      SourceLocation equalLoc, ExpressionAST* expression,
      SourceLocation semicolonLoc, const Identifier* identifier,
      ConceptSymbol* symbol) -> ConceptDefinitionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   const Identifier* identifier,
                                   ConceptSymbol* symbol)
      -> ConceptDefinitionAST*;

 protected:
  ConceptDefinitionAST() : DeclarationAST(Kind) {}
};

class DeductionGuideAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DeductionGuide;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SpecifierAST* explicitSpecifier = nullptr;
  SourceLocation identifierLoc;
  SourceLocation lparenLoc;
  ParameterDeclarationClauseAST* parameterDeclarationClause = nullptr;
  SourceLocation rparenLoc;
  SourceLocation arrowLoc;
  SimpleTemplateIdAST* templateId = nullptr;
  SourceLocation semicolonLoc;
  const Identifier* identifier = nullptr;
  DeductionGuideSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DeductionGuideAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DeductionGuideAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SpecifierAST* explicitSpecifier, SourceLocation identifierLoc,
      SourceLocation lparenLoc,
      ParameterDeclarationClauseAST* parameterDeclarationClause,
      SourceLocation rparenLoc, SourceLocation arrowLoc,
      SimpleTemplateIdAST* templateId, SourceLocation semicolonLoc,
      const Identifier* identifier, DeductionGuideSymbol* symbol)
      -> DeductionGuideAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SpecifierAST* explicitSpecifier,
      ParameterDeclarationClauseAST* parameterDeclarationClause,
      SimpleTemplateIdAST* templateId, const Identifier* identifier,
      DeductionGuideSymbol* symbol) -> DeductionGuideAST*;

 protected:
  DeductionGuideAST() : DeclarationAST(Kind) {}
};

class ExplicitInstantiationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ExplicitInstantiation;

  SourceLocation externLoc;
  SourceLocation templateLoc;
  DeclarationAST* declaration = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ExplicitInstantiationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ExplicitInstantiationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation externLoc,
                                   SourceLocation templateLoc,
                                   DeclarationAST* declaration)
      -> ExplicitInstantiationAST*;

  [[nodiscard]] static auto create(Arena* arena, DeclarationAST* declaration)
      -> ExplicitInstantiationAST*;

 protected:
  ExplicitInstantiationAST() : DeclarationAST(Kind) {}
};

class ExportDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ExportDeclaration;

  SourceLocation exportLoc;
  DeclarationAST* declaration = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ExportDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ExportDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation exportLoc,
                                   DeclarationAST* declaration)
      -> ExportDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, DeclarationAST* declaration)
      -> ExportDeclarationAST*;

 protected:
  ExportDeclarationAST() : DeclarationAST(Kind) {}
};

class ExportCompoundDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ExportCompoundDeclaration;

  SourceLocation exportLoc;
  SourceLocation lbraceLoc;
  List<DeclarationAST*>* declarationList = nullptr;
  SourceLocation rbraceLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ExportCompoundDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> ExportCompoundDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation exportLoc,
                                   SourceLocation lbraceLoc,
                                   List<DeclarationAST*>* declarationList,
                                   SourceLocation rbraceLoc)
      -> ExportCompoundDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<DeclarationAST*>* declarationList)
      -> ExportCompoundDeclarationAST*;

 protected:
  ExportCompoundDeclarationAST() : DeclarationAST(Kind) {}
};

class LinkageSpecificationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::LinkageSpecification;

  SourceLocation externLoc;
  SourceLocation stringliteralLoc;
  SourceLocation lbraceLoc;
  List<DeclarationAST*>* declarationList = nullptr;
  SourceLocation rbraceLoc;
  const StringLiteral* stringLiteral = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> LinkageSpecificationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> LinkageSpecificationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation externLoc,
                                   SourceLocation stringliteralLoc,
                                   SourceLocation lbraceLoc,
                                   List<DeclarationAST*>* declarationList,
                                   SourceLocation rbraceLoc,
                                   const StringLiteral* stringLiteral)
      -> LinkageSpecificationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<DeclarationAST*>* declarationList,
                                   const StringLiteral* stringLiteral)
      -> LinkageSpecificationAST*;

 protected:
  LinkageSpecificationAST() : DeclarationAST(Kind) {}
};

class NamespaceDefinitionAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NamespaceDefinition;

  SourceLocation inlineLoc;
  SourceLocation namespaceLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<NestedNamespaceSpecifierAST*>* nestedNamespaceSpecifierList = nullptr;
  SourceLocation identifierLoc;
  List<AttributeSpecifierAST*>* extraAttributeList = nullptr;
  SourceLocation lbraceLoc;
  List<DeclarationAST*>* declarationList = nullptr;
  SourceLocation rbraceLoc;
  const Identifier* identifier = nullptr;
  NamespaceSymbol* symbol = nullptr;
  bool isInline = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NamespaceDefinitionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NamespaceDefinitionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation inlineLoc, SourceLocation namespaceLoc,
      List<AttributeSpecifierAST*>* attributeList,
      List<NestedNamespaceSpecifierAST*>* nestedNamespaceSpecifierList,
      SourceLocation identifierLoc,
      List<AttributeSpecifierAST*>* extraAttributeList,
      SourceLocation lbraceLoc, List<DeclarationAST*>* declarationList,
      SourceLocation rbraceLoc, const Identifier* identifier,
      NamespaceSymbol* symbol, bool isInline) -> NamespaceDefinitionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      List<NestedNamespaceSpecifierAST*>* nestedNamespaceSpecifierList,
      List<AttributeSpecifierAST*>* extraAttributeList,
      List<DeclarationAST*>* declarationList, const Identifier* identifier,
      NamespaceSymbol* symbol, bool isInline) -> NamespaceDefinitionAST*;

 protected:
  NamespaceDefinitionAST() : DeclarationAST(Kind) {}
};

class EmptyDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::EmptyDeclaration;

  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> EmptyDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> EmptyDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation semicolonLoc)
      -> EmptyDeclarationAST*;

 protected:
  EmptyDeclarationAST() : DeclarationAST(Kind) {}
};

class AttributeDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AttributeDeclaration;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AttributeDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AttributeDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation semicolonLoc)
      -> AttributeDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList)
      -> AttributeDeclarationAST*;

 protected:
  AttributeDeclarationAST() : DeclarationAST(Kind) {}
};

class ModuleImportDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ModuleImportDeclaration;

  SourceLocation importLoc;
  ImportNameAST* importName = nullptr;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ModuleImportDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ModuleImportDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation importLoc,
                                   ImportNameAST* importName,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation semicolonLoc)
      -> ModuleImportDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, ImportNameAST* importName,
                                   List<AttributeSpecifierAST*>* attributeList)
      -> ModuleImportDeclarationAST*;

 protected:
  ModuleImportDeclarationAST() : DeclarationAST(Kind) {}
};

class ParameterDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ParameterDeclaration;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation thisLoc;
  List<SpecifierAST*>* typeSpecifierList = nullptr;
  DeclaratorAST* declarator = nullptr;
  SourceLocation equalLoc;
  ExpressionAST* expression = nullptr;
  const Type* type = nullptr;
  const Identifier* identifier = nullptr;
  ParameterSymbol* symbol = nullptr;
  bool isThisIntroduced = false;
  bool isPack = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ParameterDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ParameterDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation thisLoc, List<SpecifierAST*>* typeSpecifierList,
      DeclaratorAST* declarator, SourceLocation equalLoc,
      ExpressionAST* expression, const Type* type, const Identifier* identifier,
      ParameterSymbol* symbol, bool isThisIntroduced, bool isPack)
      -> ParameterDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      List<SpecifierAST*>* typeSpecifierList, DeclaratorAST* declarator,
      ExpressionAST* expression, const Type* type, const Identifier* identifier,
      ParameterSymbol* symbol, bool isThisIntroduced, bool isPack)
      -> ParameterDeclarationAST*;

 protected:
  ParameterDeclarationAST() : DeclarationAST(Kind) {}
};

class AccessDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AccessDeclaration;

  SourceLocation accessLoc;
  SourceLocation colonLoc;
  TokenKind accessSpecifier = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AccessDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AccessDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation accessLoc,
                                   SourceLocation colonLoc,
                                   TokenKind accessSpecifier)
      -> AccessDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind accessSpecifier)
      -> AccessDeclarationAST*;

 protected:
  AccessDeclarationAST() : DeclarationAST(Kind) {}
};

class ForRangeDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ForRangeDeclaration;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ForRangeDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ForRangeDeclarationAST*;

 protected:
  ForRangeDeclarationAST() : DeclarationAST(Kind) {}
};

class StructuredBindingDeclarationAST final : public DeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::StructuredBindingDeclaration;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<SpecifierAST*>* declSpecifierList = nullptr;
  SourceLocation refQualifierLoc;
  SourceLocation lbracketLoc;
  List<NameIdAST*>* bindingList = nullptr;
  SourceLocation rbracketLoc;
  ExpressionAST* initializer = nullptr;
  SourceLocation semicolonLoc;
  StructuredBindingInfo binding;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> StructuredBindingDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> StructuredBindingDeclarationAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      List<SpecifierAST*>* declSpecifierList, SourceLocation refQualifierLoc,
      SourceLocation lbracketLoc, List<NameIdAST*>* bindingList,
      SourceLocation rbracketLoc, ExpressionAST* initializer,
      SourceLocation semicolonLoc, StructuredBindingInfo binding)
      -> StructuredBindingDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* declSpecifierList,
                                   List<NameIdAST*>* bindingList,
                                   ExpressionAST* initializer,
                                   StructuredBindingInfo binding)
      -> StructuredBindingDeclarationAST*;

 protected:
  StructuredBindingDeclarationAST() : DeclarationAST(Kind) {}
};

class AsmOperandAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::AsmOperand;

  SourceLocation lbracketLoc;
  SourceLocation symbolicNameLoc;
  SourceLocation rbracketLoc;
  SourceLocation constraintLiteralLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;
  const Identifier* symbolicName = nullptr;
  const Literal* constraintLiteral = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AsmOperandAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AsmOperandAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation lbracketLoc, SourceLocation symbolicNameLoc,
      SourceLocation rbracketLoc, SourceLocation constraintLiteralLoc,
      SourceLocation lparenLoc, ExpressionAST* expression,
      SourceLocation rparenLoc, const Identifier* symbolicName,
      const Literal* constraintLiteral) -> AsmOperandAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   const Identifier* symbolicName,
                                   const Literal* constraintLiteral)
      -> AsmOperandAST*;

 protected:
  AsmOperandAST() : AST(Kind) {}
};

class AsmQualifierAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::AsmQualifier;

  SourceLocation qualifierLoc;
  TokenKind qualifier = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AsmQualifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AsmQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation qualifierLoc,
                                   TokenKind qualifier) -> AsmQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind qualifier)
      -> AsmQualifierAST*;

 protected:
  AsmQualifierAST() : AST(Kind) {}
};

class AsmClobberAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::AsmClobber;

  SourceLocation literalLoc;
  const StringLiteral* literal = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AsmClobberAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AsmClobberAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation literalLoc,
                                   const StringLiteral* literal)
      -> AsmClobberAST*;

  [[nodiscard]] static auto create(Arena* arena, const StringLiteral* literal)
      -> AsmClobberAST*;

 protected:
  AsmClobberAST() : AST(Kind) {}
};

class AsmGotoLabelAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::AsmGotoLabel;

  SourceLocation identifierLoc;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AsmGotoLabelAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AsmGotoLabelAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation identifierLoc,
                                   const Identifier* identifier)
      -> AsmGotoLabelAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier)
      -> AsmGotoLabelAST*;

 protected:
  AsmGotoLabelAST() : AST(Kind) {}
};

class SplicerAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::Splicer;

  SourceLocation lbracketLoc;
  SourceLocation colonLoc;
  SourceLocation ellipsisLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation secondColonLoc;
  SourceLocation rbracketLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SplicerAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SplicerAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lbracketLoc,
                                   SourceLocation colonLoc,
                                   SourceLocation ellipsisLoc,
                                   ExpressionAST* expression,
                                   SourceLocation secondColonLoc,
                                   SourceLocation rbracketLoc) -> SplicerAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression)
      -> SplicerAST*;

 protected:
  SplicerAST() : AST(Kind) {}
};

class GlobalModuleFragmentAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::GlobalModuleFragment;

  SourceLocation moduleLoc;
  SourceLocation semicolonLoc;
  List<DeclarationAST*>* declarationList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> GlobalModuleFragmentAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> GlobalModuleFragmentAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation moduleLoc,
                                   SourceLocation semicolonLoc,
                                   List<DeclarationAST*>* declarationList)
      -> GlobalModuleFragmentAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<DeclarationAST*>* declarationList)
      -> GlobalModuleFragmentAST*;

 protected:
  GlobalModuleFragmentAST() : AST(Kind) {}
};

class PrivateModuleFragmentAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::PrivateModuleFragment;

  SourceLocation moduleLoc;
  SourceLocation colonLoc;
  SourceLocation privateLoc;
  SourceLocation semicolonLoc;
  List<DeclarationAST*>* declarationList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> PrivateModuleFragmentAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> PrivateModuleFragmentAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation moduleLoc,
                                   SourceLocation colonLoc,
                                   SourceLocation privateLoc,
                                   SourceLocation semicolonLoc,
                                   List<DeclarationAST*>* declarationList)
      -> PrivateModuleFragmentAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<DeclarationAST*>* declarationList)
      -> PrivateModuleFragmentAST*;

 protected:
  PrivateModuleFragmentAST() : AST(Kind) {}
};

class ModuleDeclarationAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::ModuleDeclaration;

  SourceLocation exportLoc;
  SourceLocation moduleLoc;
  ModuleNameAST* moduleName = nullptr;
  ModulePartitionAST* modulePartition = nullptr;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ModuleDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ModuleDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation exportLoc,
                                   SourceLocation moduleLoc,
                                   ModuleNameAST* moduleName,
                                   ModulePartitionAST* modulePartition,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation semicolonLoc)
      -> ModuleDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, ModuleNameAST* moduleName,
                                   ModulePartitionAST* modulePartition,
                                   List<AttributeSpecifierAST*>* attributeList)
      -> ModuleDeclarationAST*;

 protected:
  ModuleDeclarationAST() : AST(Kind) {}
};

class ModuleNameAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::ModuleName;

  ModuleQualifierAST* moduleQualifier = nullptr;
  SourceLocation identifierLoc;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ModuleNameAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ModuleNameAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   ModuleQualifierAST* moduleQualifier,
                                   SourceLocation identifierLoc,
                                   const Identifier* identifier)
      -> ModuleNameAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   ModuleQualifierAST* moduleQualifier,
                                   const Identifier* identifier)
      -> ModuleNameAST*;

 protected:
  ModuleNameAST() : AST(Kind) {}
};

class ModuleQualifierAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::ModuleQualifier;

  ModuleQualifierAST* moduleQualifier = nullptr;
  SourceLocation identifierLoc;
  SourceLocation dotLoc;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ModuleQualifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ModuleQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   ModuleQualifierAST* moduleQualifier,
                                   SourceLocation identifierLoc,
                                   SourceLocation dotLoc,
                                   const Identifier* identifier)
      -> ModuleQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   ModuleQualifierAST* moduleQualifier,
                                   const Identifier* identifier)
      -> ModuleQualifierAST*;

 protected:
  ModuleQualifierAST() : AST(Kind) {}
};

class ModulePartitionAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::ModulePartition;

  SourceLocation colonLoc;
  ModuleNameAST* moduleName = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ModulePartitionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ModulePartitionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation colonLoc,
                                   ModuleNameAST* moduleName)
      -> ModulePartitionAST*;

  [[nodiscard]] static auto create(Arena* arena, ModuleNameAST* moduleName)
      -> ModulePartitionAST*;

 protected:
  ModulePartitionAST() : AST(Kind) {}
};

class ImportNameAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::ImportName;

  SourceLocation headerLoc;
  ModulePartitionAST* modulePartition = nullptr;
  ModuleNameAST* moduleName = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ImportNameAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ImportNameAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation headerLoc,
                                   ModulePartitionAST* modulePartition,
                                   ModuleNameAST* moduleName) -> ImportNameAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   ModulePartitionAST* modulePartition,
                                   ModuleNameAST* moduleName) -> ImportNameAST*;

 protected:
  ImportNameAST() : AST(Kind) {}
};

class InitDeclaratorAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::InitDeclarator;

  DeclaratorAST* declarator = nullptr;
  RequiresClauseAST* requiresClause = nullptr;
  ExpressionAST* initializer = nullptr;
  Symbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> InitDeclaratorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> InitDeclaratorAST*;

  [[nodiscard]] static auto create(Arena* arena, DeclaratorAST* declarator,
                                   RequiresClauseAST* requiresClause,
                                   ExpressionAST* initializer, Symbol* symbol)
      -> InitDeclaratorAST*;

 protected:
  InitDeclaratorAST() : AST(Kind) {}
};

class DeclaratorAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::Declarator;

  List<PtrOperatorAST*>* ptrOpList = nullptr;
  CoreDeclaratorAST* coreDeclarator = nullptr;
  List<DeclaratorChunkAST*>* declaratorChunkList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DeclaratorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DeclaratorAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<PtrOperatorAST*>* ptrOpList,
      CoreDeclaratorAST* coreDeclarator,
      List<DeclaratorChunkAST*>* declaratorChunkList) -> DeclaratorAST*;

 protected:
  DeclaratorAST() : AST(Kind) {}
};

class UsingDeclaratorAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::UsingDeclarator;

  SourceLocation typenameLoc;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  SourceLocation ellipsisLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  UsingDeclarationSymbol* symbol = nullptr;
  bool isPack = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> UsingDeclaratorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> UsingDeclaratorAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation typenameLoc,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   SourceLocation ellipsisLoc,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   UsingDeclarationSymbol* symbol, bool isPack)
      -> UsingDeclaratorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   UsingDeclarationSymbol* symbol, bool isPack)
      -> UsingDeclaratorAST*;

 protected:
  UsingDeclaratorAST() : AST(Kind) {}
};

class EnumeratorAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::Enumerator;

  SourceLocation identifierLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation equalLoc;
  ExpressionAST* expression = nullptr;
  const Identifier* identifier = nullptr;
  EnumeratorSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> EnumeratorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> EnumeratorAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation identifierLoc,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation equalLoc,
                                   ExpressionAST* expression,
                                   const Identifier* identifier,
                                   EnumeratorSymbol* symbol) -> EnumeratorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   ExpressionAST* expression,
                                   const Identifier* identifier,
                                   EnumeratorSymbol* symbol) -> EnumeratorAST*;

 protected:
  EnumeratorAST() : AST(Kind) {}
};

class TypeIdAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeId;

  List<SpecifierAST*>* typeSpecifierList = nullptr;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  DeclaratorAST* declarator = nullptr;
  const Type* type = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeIdAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<SpecifierAST*>* typeSpecifierList,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   DeclaratorAST* declarator, const Type* type)
      -> TypeIdAST*;

 protected:
  TypeIdAST() : AST(Kind) {}
};

class HandlerAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::Handler;

  SourceLocation catchLoc;
  SourceLocation lparenLoc;
  ExceptionDeclarationAST* exceptionDeclaration = nullptr;
  SourceLocation rparenLoc;
  CompoundStatementAST* statement = nullptr;
  BlockSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> HandlerAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> HandlerAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation catchLoc, SourceLocation lparenLoc,
      ExceptionDeclarationAST* exceptionDeclaration, SourceLocation rparenLoc,
      CompoundStatementAST* statement, BlockSymbol* symbol) -> HandlerAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExceptionDeclarationAST* exceptionDeclaration,
      CompoundStatementAST* statement, BlockSymbol* symbol) -> HandlerAST*;

 protected:
  HandlerAST() : AST(Kind) {}
};

class BaseSpecifierAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::BaseSpecifier;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation virtualOrAccessLoc;
  SourceLocation otherVirtualOrAccessLoc;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation templateLoc;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  SourceLocation ellipsisLoc;
  bool isTemplateIntroduced = false;
  bool isVirtual = false;
  bool isVariadic = false;
  TokenKind accessSpecifier = TokenKind::T_EOF_SYMBOL;
  BaseClassSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BaseSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BaseSpecifierAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation virtualOrAccessLoc, SourceLocation otherVirtualOrAccessLoc,
      NestedNameSpecifierAST* nestedNameSpecifier, SourceLocation templateLoc,
      UnqualifiedIdAST* unqualifiedId, SourceLocation ellipsisLoc,
      bool isTemplateIntroduced, bool isVirtual, bool isVariadic,
      TokenKind accessSpecifier, BaseClassSymbol* symbol) -> BaseSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   bool isTemplateIntroduced, bool isVirtual,
                                   bool isVariadic, TokenKind accessSpecifier,
                                   BaseClassSymbol* symbol)
      -> BaseSpecifierAST*;

 protected:
  BaseSpecifierAST() : AST(Kind) {}
};

class RequiresClauseAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::RequiresClause;

  SourceLocation requiresLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> RequiresClauseAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> RequiresClauseAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation requiresLoc,
                                   ExpressionAST* expression)
      -> RequiresClauseAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression)
      -> RequiresClauseAST*;

 protected:
  RequiresClauseAST() : AST(Kind) {}
};

class ParameterDeclarationClauseAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::ParameterDeclarationClause;

  List<ParameterDeclarationAST*>* parameterDeclarationList = nullptr;
  SourceLocation commaLoc;
  SourceLocation ellipsisLoc;
  FunctionParametersSymbol* functionParametersSymbol = nullptr;
  bool isVariadic = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ParameterDeclarationClauseAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> ParameterDeclarationClauseAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<ParameterDeclarationAST*>* parameterDeclarationList,
      SourceLocation commaLoc, SourceLocation ellipsisLoc,
      FunctionParametersSymbol* functionParametersSymbol, bool isVariadic)
      -> ParameterDeclarationClauseAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<ParameterDeclarationAST*>* parameterDeclarationList,
      FunctionParametersSymbol* functionParametersSymbol, bool isVariadic)
      -> ParameterDeclarationClauseAST*;

 protected:
  ParameterDeclarationClauseAST() : AST(Kind) {}
};

class TrailingReturnTypeAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::TrailingReturnType;

  SourceLocation minusGreaterLoc;
  TypeIdAST* typeId = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TrailingReturnTypeAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TrailingReturnTypeAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation minusGreaterLoc,
                                   TypeIdAST* typeId) -> TrailingReturnTypeAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId)
      -> TrailingReturnTypeAST*;

 protected:
  TrailingReturnTypeAST() : AST(Kind) {}
};

class LambdaSpecifierAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::LambdaSpecifier;

  SourceLocation specifierLoc;
  TokenKind specifier = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> LambdaSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> LambdaSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation specifierLoc,
                                   TokenKind specifier) -> LambdaSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind specifier)
      -> LambdaSpecifierAST*;

 protected:
  LambdaSpecifierAST() : AST(Kind) {}
};

class TypeConstraintAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeConstraint;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation identifierLoc;
  SourceLocation lessLoc;
  List<TemplateArgumentAST*>* templateArgumentList = nullptr;
  SourceLocation greaterLoc;
  const Identifier* identifier = nullptr;
  ConceptSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeConstraintAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeConstraintAST*;

  [[nodiscard]] static auto create(
      Arena* arena, NestedNameSpecifierAST* nestedNameSpecifier,
      SourceLocation identifierLoc, SourceLocation lessLoc,
      List<TemplateArgumentAST*>* templateArgumentList,
      SourceLocation greaterLoc, const Identifier* identifier,
      ConceptSymbol* symbol) -> TypeConstraintAST*;

  [[nodiscard]] static auto create(
      Arena* arena, NestedNameSpecifierAST* nestedNameSpecifier,
      List<TemplateArgumentAST*>* templateArgumentList,
      const Identifier* identifier, ConceptSymbol* symbol)
      -> TypeConstraintAST*;

 protected:
  TypeConstraintAST() : AST(Kind) {}
};

class AttributeArgumentClauseAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::AttributeArgumentClause;

  SourceLocation lparenLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> AttributeArgumentClauseAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AttributeArgumentClauseAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   List<ExpressionAST*>* expressionList,
                                   SourceLocation rparenLoc)
      -> AttributeArgumentClauseAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<ExpressionAST*>* expressionList)
      -> AttributeArgumentClauseAST*;

 protected:
  AttributeArgumentClauseAST() : AST(Kind) {}
};

class AttributeAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::Attribute;

  AttributeTokenAST* attributeToken = nullptr;
  AttributeArgumentClauseAST* attributeArgumentClause = nullptr;
  SourceLocation ellipsisLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AttributeAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AttributeAST*;

  [[nodiscard]] static auto create(
      Arena* arena, AttributeTokenAST* attributeToken,
      AttributeArgumentClauseAST* attributeArgumentClause,
      SourceLocation ellipsisLoc) -> AttributeAST*;

  [[nodiscard]] static auto create(
      Arena* arena, AttributeTokenAST* attributeToken,
      AttributeArgumentClauseAST* attributeArgumentClause) -> AttributeAST*;

 protected:
  AttributeAST() : AST(Kind) {}
};

class AttributeUsingPrefixAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::AttributeUsingPrefix;

  SourceLocation usingLoc;
  SourceLocation attributeNamespaceLoc;
  SourceLocation colonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AttributeUsingPrefixAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AttributeUsingPrefixAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation usingLoc,
                                   SourceLocation attributeNamespaceLoc,
                                   SourceLocation colonLoc)
      -> AttributeUsingPrefixAST*;

 protected:
  AttributeUsingPrefixAST() : AST(Kind) {}
};

class NewPlacementAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::NewPlacement;

  SourceLocation lparenLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NewPlacementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NewPlacementAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   List<ExpressionAST*>* expressionList,
                                   SourceLocation rparenLoc)
      -> NewPlacementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<ExpressionAST*>* expressionList)
      -> NewPlacementAST*;

 protected:
  NewPlacementAST() : AST(Kind) {}
};

class NestedNamespaceSpecifierAST final : public AST {
 public:
  static constexpr ASTKind Kind = ASTKind::NestedNamespaceSpecifier;

  SourceLocation inlineLoc;
  SourceLocation identifierLoc;
  SourceLocation scopeLoc;
  const Identifier* identifier = nullptr;
  NamespaceSymbol* symbol = nullptr;
  bool isInline = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> NestedNamespaceSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> NestedNamespaceSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation inlineLoc,
                                   SourceLocation identifierLoc,
                                   SourceLocation scopeLoc,
                                   const Identifier* identifier,
                                   NamespaceSymbol* symbol, bool isInline)
      -> NestedNamespaceSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier,
                                   NamespaceSymbol* symbol, bool isInline)
      -> NestedNamespaceSpecifierAST*;

 protected:
  NestedNamespaceSpecifierAST() : AST(Kind) {}
};

class LabeledStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::LabeledStatement;

  SourceLocation identifierLoc;
  SourceLocation colonLoc;
  StatementAST* statement = nullptr;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> LabeledStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> LabeledStatementAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation identifierLoc,
                                   SourceLocation colonLoc,
                                   StatementAST* statement,
                                   const Identifier* identifier)
      -> LabeledStatementAST*;

  [[nodiscard]] static auto create(Arena* arena, StatementAST* statement,
                                   const Identifier* identifier)
      -> LabeledStatementAST*;

 protected:
  LabeledStatementAST() : StatementAST(Kind) {}
};

class CaseStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CaseStatement;

  SourceLocation caseLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation ellipsisLoc;
  ExpressionAST* upperExpression = nullptr;
  SourceLocation colonLoc;
  std::int64_t caseValue = 0;
  StatementAST* statement = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> CaseStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> CaseStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation caseLoc, ExpressionAST* expression,
      SourceLocation ellipsisLoc, ExpressionAST* upperExpression,
      SourceLocation colonLoc, std::int64_t caseValue, StatementAST* statement)
      -> CaseStatementAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ExpressionAST* upperExpression,
                                   std::int64_t caseValue,
                                   StatementAST* statement)
      -> CaseStatementAST*;

 protected:
  CaseStatementAST() : StatementAST(Kind) {}
};

class DefaultStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DefaultStatement;

  SourceLocation defaultLoc;
  SourceLocation colonLoc;
  StatementAST* statement = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DefaultStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DefaultStatementAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation defaultLoc,
                                   SourceLocation colonLoc,
                                   StatementAST* statement)
      -> DefaultStatementAST*;

  [[nodiscard]] static auto create(Arena* arena, StatementAST* statement)
      -> DefaultStatementAST*;

 protected:
  DefaultStatementAST() : StatementAST(Kind) {}
};

class ExpressionStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ExpressionStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  ExpressionAST* expression = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ExpressionStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ExpressionStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   ExpressionAST* expression,
                                   SourceLocation semicolonLoc)
      -> ExpressionStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   ExpressionAST* expression)
      -> ExpressionStatementAST*;

 protected:
  ExpressionStatementAST() : StatementAST(Kind) {}
};

class CompoundStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CompoundStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation lbraceLoc;
  List<StatementAST*>* statementList = nullptr;
  SourceLocation rbraceLoc;
  BlockSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> CompoundStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> CompoundStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation lbraceLoc, List<StatementAST*>* statementList,
      SourceLocation rbraceLoc, BlockSymbol* symbol) -> CompoundStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<StatementAST*>* statementList,
                                   BlockSymbol* symbol)
      -> CompoundStatementAST*;

 protected:
  CompoundStatementAST() : StatementAST(Kind) {}
};

class IfStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::IfStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation ifLoc;
  SourceLocation constexprLoc;
  SourceLocation lparenLoc;
  StatementAST* initializer = nullptr;
  ExpressionAST* condition = nullptr;
  SourceLocation rparenLoc;
  StatementAST* statement = nullptr;
  SourceLocation elseLoc;
  StatementAST* elseStatement = nullptr;
  BlockSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> IfStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> IfStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation ifLoc, SourceLocation constexprLoc,
      SourceLocation lparenLoc, StatementAST* initializer,
      ExpressionAST* condition, SourceLocation rparenLoc,
      StatementAST* statement, SourceLocation elseLoc,
      StatementAST* elseStatement, BlockSymbol* symbol) -> IfStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   StatementAST* initializer,
                                   ExpressionAST* condition,
                                   StatementAST* statement,
                                   StatementAST* elseStatement,
                                   BlockSymbol* symbol) -> IfStatementAST*;

 protected:
  IfStatementAST() : StatementAST(Kind) {}
};

class ConstevalIfStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConstevalIfStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation ifLoc;
  SourceLocation exclaimLoc;
  SourceLocation constvalLoc;
  StatementAST* statement = nullptr;
  SourceLocation elseLoc;
  StatementAST* elseStatement = nullptr;
  bool isNot = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConstevalIfStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConstevalIfStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation ifLoc, SourceLocation exclaimLoc,
      SourceLocation constvalLoc, StatementAST* statement,
      SourceLocation elseLoc, StatementAST* elseStatement, bool isNot)
      -> ConstevalIfStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   StatementAST* statement,
                                   StatementAST* elseStatement, bool isNot)
      -> ConstevalIfStatementAST*;

 protected:
  ConstevalIfStatementAST() : StatementAST(Kind) {}
};

class SwitchStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SwitchStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation switchLoc;
  SourceLocation lparenLoc;
  StatementAST* initializer = nullptr;
  ExpressionAST* condition = nullptr;
  SourceLocation rparenLoc;
  StatementAST* statement = nullptr;
  BlockSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SwitchStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SwitchStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation switchLoc, SourceLocation lparenLoc,
      StatementAST* initializer, ExpressionAST* condition,
      SourceLocation rparenLoc, StatementAST* statement, BlockSymbol* symbol)
      -> SwitchStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   StatementAST* initializer,
                                   ExpressionAST* condition,
                                   StatementAST* statement, BlockSymbol* symbol)
      -> SwitchStatementAST*;

 protected:
  SwitchStatementAST() : StatementAST(Kind) {}
};

class WhileStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::WhileStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation whileLoc;
  SourceLocation lparenLoc;
  ExpressionAST* condition = nullptr;
  SourceLocation rparenLoc;
  StatementAST* statement = nullptr;
  BlockSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> WhileStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> WhileStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation whileLoc, SourceLocation lparenLoc,
      ExpressionAST* condition, SourceLocation rparenLoc,
      StatementAST* statement, BlockSymbol* symbol) -> WhileStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   ExpressionAST* condition,
                                   StatementAST* statement, BlockSymbol* symbol)
      -> WhileStatementAST*;

 protected:
  WhileStatementAST() : StatementAST(Kind) {}
};

class DoStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DoStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation doLoc;
  StatementAST* statement = nullptr;
  SourceLocation whileLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;
  SourceLocation semicolonLoc;
  BlockSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DoStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DoStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation doLoc, StatementAST* statement, SourceLocation whileLoc,
      SourceLocation lparenLoc, ExpressionAST* expression,
      SourceLocation rparenLoc, SourceLocation semicolonLoc,
      BlockSymbol* symbol) -> DoStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   StatementAST* statement,
                                   ExpressionAST* expression,
                                   BlockSymbol* symbol) -> DoStatementAST*;

 protected:
  DoStatementAST() : StatementAST(Kind) {}
};

class ForRangeStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ForRangeStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation forLoc;
  SourceLocation lparenLoc;
  StatementAST* initializer = nullptr;
  DeclarationAST* rangeDeclaration = nullptr;
  SourceLocation colonLoc;
  ExpressionAST* rangeInitializer = nullptr;
  SourceLocation rparenLoc;
  StatementAST* statement = nullptr;
  BlockSymbol* symbol = nullptr;
  ForRangeStatementInfo range;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ForRangeStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ForRangeStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation forLoc, SourceLocation lparenLoc,
      StatementAST* initializer, DeclarationAST* rangeDeclaration,
      SourceLocation colonLoc, ExpressionAST* rangeInitializer,
      SourceLocation rparenLoc, StatementAST* statement, BlockSymbol* symbol,
      ForRangeStatementInfo range) -> ForRangeStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   StatementAST* initializer,
                                   DeclarationAST* rangeDeclaration,
                                   ExpressionAST* rangeInitializer,
                                   StatementAST* statement, BlockSymbol* symbol,
                                   ForRangeStatementInfo range)
      -> ForRangeStatementAST*;

 protected:
  ForRangeStatementAST() : StatementAST(Kind) {}
};

class ForStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ForStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation forLoc;
  SourceLocation lparenLoc;
  StatementAST* initializer = nullptr;
  ExpressionAST* condition = nullptr;
  SourceLocation semicolonLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;
  StatementAST* statement = nullptr;
  BlockSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ForStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ForStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      SourceLocation forLoc, SourceLocation lparenLoc,
      StatementAST* initializer, ExpressionAST* condition,
      SourceLocation semicolonLoc, ExpressionAST* expression,
      SourceLocation rparenLoc, StatementAST* statement, BlockSymbol* symbol)
      -> ForStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   StatementAST* initializer,
                                   ExpressionAST* condition,
                                   ExpressionAST* expression,
                                   StatementAST* statement, BlockSymbol* symbol)
      -> ForStatementAST*;

 protected:
  ForStatementAST() : StatementAST(Kind) {}
};

class BreakStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BreakStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation breakLoc;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BreakStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BreakStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation breakLoc,
                                   SourceLocation semicolonLoc)
      -> BreakStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList)
      -> BreakStatementAST*;

 protected:
  BreakStatementAST() : StatementAST(Kind) {}
};

class ContinueStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ContinueStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation continueLoc;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ContinueStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ContinueStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation continueLoc,
                                   SourceLocation semicolonLoc)
      -> ContinueStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList)
      -> ContinueStatementAST*;

 protected:
  ContinueStatementAST() : StatementAST(Kind) {}
};

class ReturnStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ReturnStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation returnLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ReturnStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ReturnStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation returnLoc,
                                   ExpressionAST* expression,
                                   SourceLocation semicolonLoc)
      -> ReturnStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   ExpressionAST* expression)
      -> ReturnStatementAST*;

 protected:
  ReturnStatementAST() : StatementAST(Kind) {}
};

class CoroutineReturnStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CoroutineReturnStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation coreturnLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> CoroutineReturnStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> CoroutineReturnStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation coreturnLoc,
                                   ExpressionAST* expression,
                                   SourceLocation semicolonLoc)
      -> CoroutineReturnStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   ExpressionAST* expression)
      -> CoroutineReturnStatementAST*;

 protected:
  CoroutineReturnStatementAST() : StatementAST(Kind) {}
};

class GotoStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::GotoStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  ExpressionAST* expression = nullptr;
  SourceLocation gotoLoc;
  SourceLocation starLoc;
  SourceLocation identifierLoc;
  SourceLocation semicolonLoc;
  const Identifier* identifier = nullptr;
  bool isIndirect = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> GotoStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> GotoStatementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      ExpressionAST* expression, SourceLocation gotoLoc, SourceLocation starLoc,
      SourceLocation identifierLoc, SourceLocation semicolonLoc,
      const Identifier* identifier, bool isIndirect) -> GotoStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   ExpressionAST* expression,
                                   const Identifier* identifier,
                                   bool isIndirect) -> GotoStatementAST*;

 protected:
  GotoStatementAST() : StatementAST(Kind) {}
};

class DeclarationStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DeclarationStatement;

  DeclarationAST* declaration = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DeclarationStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DeclarationStatementAST*;

  [[nodiscard]] static auto create(Arena* arena, DeclarationAST* declaration)
      -> DeclarationStatementAST*;

 protected:
  DeclarationStatementAST() : StatementAST(Kind) {}
};

class TryBlockStatementAST final : public StatementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TryBlockStatement;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation tryLoc;
  CompoundStatementAST* statement = nullptr;
  List<HandlerAST*>* handlerList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TryBlockStatementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TryBlockStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation tryLoc,
                                   CompoundStatementAST* statement,
                                   List<HandlerAST*>* handlerList)
      -> TryBlockStatementAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   CompoundStatementAST* statement,
                                   List<HandlerAST*>* handlerList)
      -> TryBlockStatementAST*;

 protected:
  TryBlockStatementAST() : StatementAST(Kind) {}
};

class CharLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CharLiteralExpression;

  SourceLocation literalLoc;
  const CharLiteral* literal = nullptr;
  ExpressionAST* literalOperatorCall = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> CharLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> CharLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation literalLoc,
                                   const CharLiteral* literal,
                                   ExpressionAST* literalOperatorCall,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> CharLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, const CharLiteral* literal,
                                   ExpressionAST* literalOperatorCall,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> CharLiteralExpressionAST*;

 protected:
  CharLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class BoolLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BoolLiteralExpression;

  SourceLocation literalLoc;
  bool isTrue = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BoolLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BoolLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation literalLoc,
                                   bool isTrue, ValueCategory valueCategory,
                                   const Type* type)
      -> BoolLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, bool isTrue,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> BoolLiteralExpressionAST*;

 protected:
  BoolLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class IntLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::IntLiteralExpression;

  SourceLocation literalLoc;
  const IntegerLiteral* literal = nullptr;
  ExpressionAST* literalOperatorCall = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> IntLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> IntLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation literalLoc,
                                   const IntegerLiteral* literal,
                                   ExpressionAST* literalOperatorCall,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> IntLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, const IntegerLiteral* literal,
                                   ExpressionAST* literalOperatorCall,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> IntLiteralExpressionAST*;

 protected:
  IntLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class FloatLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::FloatLiteralExpression;

  SourceLocation literalLoc;
  const FloatLiteral* literal = nullptr;
  ExpressionAST* literalOperatorCall = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> FloatLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> FloatLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation literalLoc,
                                   const FloatLiteral* literal,
                                   ExpressionAST* literalOperatorCall,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> FloatLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, const FloatLiteral* literal,
                                   ExpressionAST* literalOperatorCall,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> FloatLiteralExpressionAST*;

 protected:
  FloatLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class NullptrLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NullptrLiteralExpression;

  SourceLocation literalLoc;
  TokenKind literal = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> NullptrLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> NullptrLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation literalLoc,
                                   TokenKind literal,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> NullptrLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind literal,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> NullptrLiteralExpressionAST*;

 protected:
  NullptrLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class StringLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::StringLiteralExpression;

  SourceLocation literalLoc;
  const StringLiteral* literal = nullptr;
  TokenKind encoding = TokenKind::T_STRING_LITERAL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> StringLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> StringLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation literalLoc,
                                   const StringLiteral* literal,
                                   TokenKind encoding,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> StringLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, const StringLiteral* literal,
                                   TokenKind encoding,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> StringLiteralExpressionAST*;

 protected:
  StringLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class UserDefinedStringLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::UserDefinedStringLiteralExpression;

  SourceLocation literalLoc;
  const StringLiteral* literal = nullptr;
  ExpressionAST* literalOperatorCall = nullptr;
  TokenKind encoding = TokenKind::T_STRING_LITERAL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> UserDefinedStringLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> UserDefinedStringLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation literalLoc,
                                   const StringLiteral* literal,
                                   ExpressionAST* literalOperatorCall,
                                   TokenKind encoding,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> UserDefinedStringLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, const StringLiteral* literal,
                                   ExpressionAST* literalOperatorCall,
                                   TokenKind encoding,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> UserDefinedStringLiteralExpressionAST*;

 protected:
  UserDefinedStringLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class ObjectLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ObjectLiteralExpression;

  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;
  BracedInitListAST* bracedInitList = nullptr;
  VariableSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ObjectLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ObjectLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   TypeIdAST* typeId, SourceLocation rparenLoc,
                                   BracedInitListAST* bracedInitList,
                                   VariableSymbol* symbol,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> ObjectLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   BracedInitListAST* bracedInitList,
                                   VariableSymbol* symbol,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> ObjectLiteralExpressionAST*;

 protected:
  ObjectLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class ThisExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ThisExpression;

  SourceLocation thisLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ThisExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ThisExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation thisLoc,
                                   ValueCategory valueCategory,
                                   const Type* type) -> ThisExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ValueCategory valueCategory,
                                   const Type* type) -> ThisExpressionAST*;

 protected:
  ThisExpressionAST() : ExpressionAST(Kind) {}
};

class PackIndexExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PackIndexExpression;

  IdExpressionAST* packExpression = nullptr;
  SourceLocation ellipsisLoc;
  SourceLocation lbracketLoc;
  ExpressionAST* indexExpression = nullptr;
  SourceLocation rbracketLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> PackIndexExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> PackIndexExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, IdExpressionAST* packExpression, SourceLocation ellipsisLoc,
      SourceLocation lbracketLoc, ExpressionAST* indexExpression,
      SourceLocation rbracketLoc, ValueCategory valueCategory, const Type* type)
      -> PackIndexExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   IdExpressionAST* packExpression,
                                   ExpressionAST* indexExpression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> PackIndexExpressionAST*;

 protected:
  PackIndexExpressionAST() : ExpressionAST(Kind) {}
};

class GenericSelectionExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::GenericSelectionExpression;

  SourceLocation genericLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation commaLoc;
  List<GenericAssociationAST*>* genericAssociationList = nullptr;
  SourceLocation rparenLoc;
  int matchedAssocIndex = -1;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> GenericSelectionExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> GenericSelectionExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation genericLoc, SourceLocation lparenLoc,
      ExpressionAST* expression, SourceLocation commaLoc,
      List<GenericAssociationAST*>* genericAssociationList,
      SourceLocation rparenLoc, int matchedAssocIndex,
      ValueCategory valueCategory, const Type* type)
      -> GenericSelectionExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* expression,
      List<GenericAssociationAST*>* genericAssociationList,
      int matchedAssocIndex, ValueCategory valueCategory, const Type* type)
      -> GenericSelectionExpressionAST*;

 protected:
  GenericSelectionExpressionAST() : ExpressionAST(Kind) {}
};

class NestedStatementExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NestedStatementExpression;

  SourceLocation lparenLoc;
  CompoundStatementAST* statement = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> NestedStatementExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> NestedStatementExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   CompoundStatementAST* statement,
                                   SourceLocation rparenLoc,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> NestedStatementExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   CompoundStatementAST* statement,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> NestedStatementExpressionAST*;

 protected:
  NestedStatementExpressionAST() : ExpressionAST(Kind) {}
};

class DefaultInitializerExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DefaultInitializerExpression;

  ExpressionAST* expression = nullptr;
  DefaultInitializerContext context;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> DefaultInitializerExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> DefaultInitializerExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   DefaultInitializerContext context,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> DefaultInitializerExpressionAST*;

 protected:
  DefaultInitializerExpressionAST() : ExpressionAST(Kind) {}
};

class NestedExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NestedExpression;

  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NestedExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NestedExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation rparenLoc,
                                   ValueCategory valueCategory,
                                   const Type* type) -> NestedExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> NestedExpressionAST*;

 protected:
  NestedExpressionAST() : ExpressionAST(Kind) {}
};

class IdExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::IdExpression;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation templateLoc;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  Symbol* symbol = nullptr;
  bool isTemplateIntroduced = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> IdExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> IdExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SourceLocation templateLoc,
                                   UnqualifiedIdAST* unqualifiedId,
                                   Symbol* symbol, bool isTemplateIntroduced,
                                   ValueCategory valueCategory,
                                   const Type* type) -> IdExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   Symbol* symbol, bool isTemplateIntroduced,
                                   ValueCategory valueCategory,
                                   const Type* type) -> IdExpressionAST*;

 protected:
  IdExpressionAST() : ExpressionAST(Kind) {}
};

class LambdaExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::LambdaExpression;

  SourceLocation lbracketLoc;
  SourceLocation captureDefaultLoc;
  List<LambdaCaptureAST*>* captureList = nullptr;
  SourceLocation rbracketLoc;
  SourceLocation lessLoc;
  List<TemplateParameterAST*>* templateParameterList = nullptr;
  SourceLocation greaterLoc;
  RequiresClauseAST* templateRequiresClause = nullptr;
  List<AttributeSpecifierAST*>* expressionAttributeList = nullptr;
  SourceLocation lparenLoc;
  ParameterDeclarationClauseAST* parameterDeclarationClause = nullptr;
  SourceLocation rparenLoc;
  List<AttributeSpecifierAST*>* gnuAtributeList = nullptr;
  List<LambdaSpecifierAST*>* lambdaSpecifierList = nullptr;
  ExceptionSpecifierAST* exceptionSpecifier = nullptr;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  TrailingReturnTypeAST* trailingReturnType = nullptr;
  RequiresClauseAST* requiresClause = nullptr;
  CompoundStatementAST* statement = nullptr;
  TokenKind captureDefault = TokenKind::T_EOF_SYMBOL;
  LambdaSymbol* symbol = nullptr;
  FunctionSymbol* constructorSymbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> LambdaExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> LambdaExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation lbracketLoc,
      SourceLocation captureDefaultLoc, List<LambdaCaptureAST*>* captureList,
      SourceLocation rbracketLoc, SourceLocation lessLoc,
      List<TemplateParameterAST*>* templateParameterList,
      SourceLocation greaterLoc, RequiresClauseAST* templateRequiresClause,
      List<AttributeSpecifierAST*>* expressionAttributeList,
      SourceLocation lparenLoc,
      ParameterDeclarationClauseAST* parameterDeclarationClause,
      SourceLocation rparenLoc, List<AttributeSpecifierAST*>* gnuAtributeList,
      List<LambdaSpecifierAST*>* lambdaSpecifierList,
      ExceptionSpecifierAST* exceptionSpecifier,
      List<AttributeSpecifierAST*>* attributeList,
      TrailingReturnTypeAST* trailingReturnType,
      RequiresClauseAST* requiresClause, CompoundStatementAST* statement,
      TokenKind captureDefault, LambdaSymbol* symbol,
      FunctionSymbol* constructorSymbol, ValueCategory valueCategory,
      const Type* type) -> LambdaExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<LambdaCaptureAST*>* captureList,
      List<TemplateParameterAST*>* templateParameterList,
      RequiresClauseAST* templateRequiresClause,
      List<AttributeSpecifierAST*>* expressionAttributeList,
      ParameterDeclarationClauseAST* parameterDeclarationClause,
      List<AttributeSpecifierAST*>* gnuAtributeList,
      List<LambdaSpecifierAST*>* lambdaSpecifierList,
      ExceptionSpecifierAST* exceptionSpecifier,
      List<AttributeSpecifierAST*>* attributeList,
      TrailingReturnTypeAST* trailingReturnType,
      RequiresClauseAST* requiresClause, CompoundStatementAST* statement,
      TokenKind captureDefault, LambdaSymbol* symbol,
      FunctionSymbol* constructorSymbol, ValueCategory valueCategory,
      const Type* type) -> LambdaExpressionAST*;

 protected:
  LambdaExpressionAST() : ExpressionAST(Kind) {}
};

class BlockLiteralExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BlockLiteralExpression;

  SourceLocation caretLoc;
  List<SpecifierAST*>* typeSpecifierList = nullptr;
  DeclaratorAST* declarator = nullptr;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  CompoundStatementAST* statement = nullptr;
  BlockLiteralSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BlockLiteralExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BlockLiteralExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation caretLoc,
                                   List<SpecifierAST*>* typeSpecifierList,
                                   DeclaratorAST* declarator,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   CompoundStatementAST* statement,
                                   BlockLiteralSymbol* symbol,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> BlockLiteralExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<SpecifierAST*>* typeSpecifierList,
      DeclaratorAST* declarator, List<AttributeSpecifierAST*>* attributeList,
      CompoundStatementAST* statement, BlockLiteralSymbol* symbol,
      ValueCategory valueCategory, const Type* type)
      -> BlockLiteralExpressionAST*;

 protected:
  BlockLiteralExpressionAST() : ExpressionAST(Kind) {}
};

class FoldExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::FoldExpression;

  SourceLocation lparenLoc;
  ExpressionAST* leftExpression = nullptr;
  SourceLocation opLoc;
  SourceLocation ellipsisLoc;
  SourceLocation foldOpLoc;
  ExpressionAST* rightExpression = nullptr;
  SourceLocation rparenLoc;
  TokenKind op = TokenKind::T_EOF_SYMBOL;
  TokenKind foldOp = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> FoldExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> FoldExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation lparenLoc, ExpressionAST* leftExpression,
      SourceLocation opLoc, SourceLocation ellipsisLoc,
      SourceLocation foldOpLoc, ExpressionAST* rightExpression,
      SourceLocation rparenLoc, TokenKind op, TokenKind foldOp,
      ValueCategory valueCategory, const Type* type) -> FoldExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* leftExpression,
                                   ExpressionAST* rightExpression, TokenKind op,
                                   TokenKind foldOp,
                                   ValueCategory valueCategory,
                                   const Type* type) -> FoldExpressionAST*;

 protected:
  FoldExpressionAST() : ExpressionAST(Kind) {}
};

class RightFoldExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::RightFoldExpression;

  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation opLoc;
  SourceLocation ellipsisLoc;
  SourceLocation rparenLoc;
  TokenKind op = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> RightFoldExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> RightFoldExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation opLoc,
                                   SourceLocation ellipsisLoc,
                                   SourceLocation rparenLoc, TokenKind op,
                                   ValueCategory valueCategory,
                                   const Type* type) -> RightFoldExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   TokenKind op, ValueCategory valueCategory,
                                   const Type* type) -> RightFoldExpressionAST*;

 protected:
  RightFoldExpressionAST() : ExpressionAST(Kind) {}
};

class LeftFoldExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::LeftFoldExpression;

  SourceLocation lparenLoc;
  SourceLocation ellipsisLoc;
  SourceLocation opLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;
  TokenKind op = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> LeftFoldExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> LeftFoldExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   SourceLocation ellipsisLoc,
                                   SourceLocation opLoc,
                                   ExpressionAST* expression,
                                   SourceLocation rparenLoc, TokenKind op,
                                   ValueCategory valueCategory,
                                   const Type* type) -> LeftFoldExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   TokenKind op, ValueCategory valueCategory,
                                   const Type* type) -> LeftFoldExpressionAST*;

 protected:
  LeftFoldExpressionAST() : ExpressionAST(Kind) {}
};

class RequiresExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::RequiresExpression;

  SourceLocation requiresLoc;
  SourceLocation lparenLoc;
  ParameterDeclarationClauseAST* parameterDeclarationClause = nullptr;
  SourceLocation rparenLoc;
  SourceLocation lbraceLoc;
  List<RequirementAST*>* requirementList = nullptr;
  SourceLocation rbraceLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> RequiresExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> RequiresExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation requiresLoc, SourceLocation lparenLoc,
      ParameterDeclarationClauseAST* parameterDeclarationClause,
      SourceLocation rparenLoc, SourceLocation lbraceLoc,
      List<RequirementAST*>* requirementList, SourceLocation rbraceLoc,
      ValueCategory valueCategory, const Type* type) -> RequiresExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ParameterDeclarationClauseAST* parameterDeclarationClause,
      List<RequirementAST*>* requirementList, ValueCategory valueCategory,
      const Type* type) -> RequiresExpressionAST*;

 protected:
  RequiresExpressionAST() : ExpressionAST(Kind) {}
};

class VaArgExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::VaArgExpression;

  SourceLocation vaArgLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation commaLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> VaArgExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> VaArgExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation vaArgLoc,
                                   SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation commaLoc, TypeIdAST* typeId,
                                   SourceLocation rparenLoc,
                                   ValueCategory valueCategory,
                                   const Type* type) -> VaArgExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   TypeIdAST* typeId,
                                   ValueCategory valueCategory,
                                   const Type* type) -> VaArgExpressionAST*;

 protected:
  VaArgExpressionAST() : ExpressionAST(Kind) {}
};

class SubscriptExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SubscriptExpression;

  ExpressionAST* baseExpression = nullptr;
  SourceLocation lbracketLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation rbracketLoc;
  FunctionSymbol* symbol = nullptr;
  bool isVirtualDispatch = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SubscriptExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SubscriptExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* baseExpression, SourceLocation lbracketLoc,
      List<ExpressionAST*>* expressionList, SourceLocation rbracketLoc,
      FunctionSymbol* symbol, bool isVirtualDispatch,
      ValueCategory valueCategory, const Type* type) -> SubscriptExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* baseExpression,
                                   List<ExpressionAST*>* expressionList,
                                   FunctionSymbol* symbol,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type) -> SubscriptExpressionAST*;

 protected:
  SubscriptExpressionAST() : ExpressionAST(Kind) {}
};

class CallExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CallExpression;

  ExpressionAST* baseExpression = nullptr;
  SourceLocation lparenLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation rparenLoc;
  bool isVirtualDispatch = false;
  FunctionSymbol* constructorSymbol = nullptr;
  ScopeSymbol* reflectionScope = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> CallExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> CallExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* baseExpression, SourceLocation lparenLoc,
      List<ExpressionAST*>* expressionList, SourceLocation rparenLoc,
      bool isVirtualDispatch, FunctionSymbol* constructorSymbol,
      ScopeSymbol* reflectionScope, ValueCategory valueCategory,
      const Type* type) -> CallExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* baseExpression,
                                   List<ExpressionAST*>* expressionList,
                                   bool isVirtualDispatch,
                                   FunctionSymbol* constructorSymbol,
                                   ScopeSymbol* reflectionScope,
                                   ValueCategory valueCategory,
                                   const Type* type) -> CallExpressionAST*;

 protected:
  CallExpressionAST() : ExpressionAST(Kind) {}
};

class TypeConstructionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeConstruction;

  SpecifierAST* typeSpecifier = nullptr;
  SourceLocation lparenLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation rparenLoc;
  FunctionSymbol* constructorSymbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeConstructionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeConstructionAST*;

  [[nodiscard]] static auto create(Arena* arena, SpecifierAST* typeSpecifier,
                                   SourceLocation lparenLoc,
                                   List<ExpressionAST*>* expressionList,
                                   SourceLocation rparenLoc,
                                   FunctionSymbol* constructorSymbol,
                                   ValueCategory valueCategory,
                                   const Type* type) -> TypeConstructionAST*;

  [[nodiscard]] static auto create(Arena* arena, SpecifierAST* typeSpecifier,
                                   List<ExpressionAST*>* expressionList,
                                   FunctionSymbol* constructorSymbol,
                                   ValueCategory valueCategory,
                                   const Type* type) -> TypeConstructionAST*;

 protected:
  TypeConstructionAST() : ExpressionAST(Kind) {}
};

class BracedTypeConstructionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BracedTypeConstruction;

  SpecifierAST* typeSpecifier = nullptr;
  BracedInitListAST* bracedInitList = nullptr;
  FunctionSymbol* constructorSymbol = nullptr;
  ObjectInitializationInfo initialization;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BracedTypeConstructionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BracedTypeConstructionAST*;

  [[nodiscard]] static auto create(Arena* arena, SpecifierAST* typeSpecifier,
                                   BracedInitListAST* bracedInitList,
                                   FunctionSymbol* constructorSymbol,
                                   ObjectInitializationInfo initialization,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> BracedTypeConstructionAST*;

 protected:
  BracedTypeConstructionAST() : ExpressionAST(Kind) {}
};

class SpliceMemberExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SpliceMemberExpression;

  ExpressionAST* baseExpression = nullptr;
  SourceLocation accessLoc;
  SourceLocation templateLoc;
  SplicerAST* splicer = nullptr;
  SpliceExpressionInfo splice;
  Symbol* symbol = nullptr;
  TokenKind accessOp = TokenKind::T_EOF_SYMBOL;
  bool isTemplateIntroduced = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SpliceMemberExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SpliceMemberExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* baseExpression, SourceLocation accessLoc,
      SourceLocation templateLoc, SplicerAST* splicer,
      SpliceExpressionInfo splice, Symbol* symbol, TokenKind accessOp,
      bool isTemplateIntroduced, ValueCategory valueCategory, const Type* type)
      -> SpliceMemberExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* baseExpression, SplicerAST* splicer,
      SpliceExpressionInfo splice, Symbol* symbol, TokenKind accessOp,
      bool isTemplateIntroduced, ValueCategory valueCategory, const Type* type)
      -> SpliceMemberExpressionAST*;

 protected:
  SpliceMemberExpressionAST() : ExpressionAST(Kind) {}
};

class MemberExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::MemberExpression;

  ExpressionAST* baseExpression = nullptr;
  SourceLocation accessLoc;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation templateLoc;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  Symbol* symbol = nullptr;
  TokenKind accessOp = TokenKind::T_EOF_SYMBOL;
  bool isTemplateIntroduced = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> MemberExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> MemberExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* baseExpression, SourceLocation accessLoc,
      NestedNameSpecifierAST* nestedNameSpecifier, SourceLocation templateLoc,
      UnqualifiedIdAST* unqualifiedId, Symbol* symbol, TokenKind accessOp,
      bool isTemplateIntroduced, ValueCategory valueCategory, const Type* type)
      -> MemberExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* baseExpression,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   Symbol* symbol, TokenKind accessOp,
                                   bool isTemplateIntroduced,
                                   ValueCategory valueCategory,
                                   const Type* type) -> MemberExpressionAST*;

 protected:
  MemberExpressionAST() : ExpressionAST(Kind) {}
};

class PostIncrExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PostIncrExpression;

  ExpressionAST* baseExpression = nullptr;
  SourceLocation opLoc;
  TokenKind op = TokenKind::T_EOF_SYMBOL;
  FunctionSymbol* symbol = nullptr;
  bool isVirtualDispatch = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> PostIncrExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> PostIncrExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* baseExpression,
                                   SourceLocation opLoc, TokenKind op,
                                   FunctionSymbol* symbol,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type) -> PostIncrExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* baseExpression,
                                   TokenKind op, FunctionSymbol* symbol,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type) -> PostIncrExpressionAST*;

 protected:
  PostIncrExpressionAST() : ExpressionAST(Kind) {}
};

class CppCastExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CppCastExpression;

  SourceLocation castLoc;
  SourceLocation lessLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation greaterLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;
  TokenKind castOp = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> CppCastExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> CppCastExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation castLoc, SourceLocation lessLoc,
      TypeIdAST* typeId, SourceLocation greaterLoc, SourceLocation lparenLoc,
      ExpressionAST* expression, SourceLocation rparenLoc, TokenKind castOp,
      ValueCategory valueCategory, const Type* type) -> CppCastExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   ExpressionAST* expression, TokenKind castOp,
                                   ValueCategory valueCategory,
                                   const Type* type) -> CppCastExpressionAST*;

 protected:
  CppCastExpressionAST() : ExpressionAST(Kind) {}
};

class BuiltinBitCastExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BuiltinBitCastExpression;

  SourceLocation castLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation commaLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> BuiltinBitCastExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> BuiltinBitCastExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation castLoc, SourceLocation lparenLoc,
      TypeIdAST* typeId, SourceLocation commaLoc, ExpressionAST* expression,
      SourceLocation rparenLoc, ValueCategory valueCategory, const Type* type)
      -> BuiltinBitCastExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> BuiltinBitCastExpressionAST*;

 protected:
  BuiltinBitCastExpressionAST() : ExpressionAST(Kind) {}
};

class BuiltinConvertVectorExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BuiltinConvertVectorExpression;

  SourceLocation convertVectorLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation commaLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> BuiltinConvertVectorExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> BuiltinConvertVectorExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation convertVectorLoc, SourceLocation lparenLoc,
      ExpressionAST* expression, SourceLocation commaLoc, TypeIdAST* typeId,
      SourceLocation rparenLoc, ValueCategory valueCategory, const Type* type)
      -> BuiltinConvertVectorExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   TypeIdAST* typeId,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> BuiltinConvertVectorExpressionAST*;

 protected:
  BuiltinConvertVectorExpressionAST() : ExpressionAST(Kind) {}
};

class BuiltinOffsetofExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BuiltinOffsetofExpression;

  SourceLocation offsetofLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation commaLoc;
  SourceLocation identifierLoc;
  List<DesignatorAST*>* designatorList = nullptr;
  SourceLocation rparenLoc;
  const Identifier* identifier = nullptr;
  FieldSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> BuiltinOffsetofExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> BuiltinOffsetofExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation offsetofLoc, SourceLocation lparenLoc,
      TypeIdAST* typeId, SourceLocation commaLoc, SourceLocation identifierLoc,
      List<DesignatorAST*>* designatorList, SourceLocation rparenLoc,
      const Identifier* identifier, FieldSymbol* symbol,
      ValueCategory valueCategory, const Type* type)
      -> BuiltinOffsetofExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   List<DesignatorAST*>* designatorList,
                                   const Identifier* identifier,
                                   FieldSymbol* symbol,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> BuiltinOffsetofExpressionAST*;

 protected:
  BuiltinOffsetofExpressionAST() : ExpressionAST(Kind) {}
};

class TypeidExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeidExpression;

  SourceLocation typeidLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeidExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeidExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation typeidLoc,
                                   SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation rparenLoc,
                                   ValueCategory valueCategory,
                                   const Type* type) -> TypeidExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> TypeidExpressionAST*;

 protected:
  TypeidExpressionAST() : ExpressionAST(Kind) {}
};

class TypeidOfTypeExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeidOfTypeExpression;

  SourceLocation typeidLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeidOfTypeExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeidOfTypeExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation typeidLoc,
                                   SourceLocation lparenLoc, TypeIdAST* typeId,
                                   SourceLocation rparenLoc,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> TypeidOfTypeExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> TypeidOfTypeExpressionAST*;

 protected:
  TypeidOfTypeExpressionAST() : ExpressionAST(Kind) {}
};

class SpliceExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SpliceExpression;

  SplicerAST* splicer = nullptr;
  SpliceExpressionInfo splice;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SpliceExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SpliceExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SplicerAST* splicer,
                                   SpliceExpressionInfo splice,
                                   ValueCategory valueCategory,
                                   const Type* type) -> SpliceExpressionAST*;

 protected:
  SpliceExpressionAST() : ExpressionAST(Kind) {}
};

class GlobalScopeReflectExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::GlobalScopeReflectExpression;

  SourceLocation caretCaretLoc;
  SourceLocation scopeLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> GlobalScopeReflectExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> GlobalScopeReflectExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation caretCaretLoc,
                                   SourceLocation scopeLoc,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> GlobalScopeReflectExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ValueCategory valueCategory,
                                   const Type* type)
      -> GlobalScopeReflectExpressionAST*;

 protected:
  GlobalScopeReflectExpressionAST() : ExpressionAST(Kind) {}
};

class NamespaceReflectExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NamespaceReflectExpression;

  SourceLocation caretCaretLoc;
  SourceLocation identifierLoc;
  const Identifier* identifier = nullptr;
  NamespaceSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> NamespaceReflectExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> NamespaceReflectExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation caretCaretLoc,
                                   SourceLocation identifierLoc,
                                   const Identifier* identifier,
                                   NamespaceSymbol* symbol,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> NamespaceReflectExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier,
                                   NamespaceSymbol* symbol,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> NamespaceReflectExpressionAST*;

 protected:
  NamespaceReflectExpressionAST() : ExpressionAST(Kind) {}
};

class TypeIdReflectExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeIdReflectExpression;

  SourceLocation caretCaretLoc;
  TypeIdAST* typeId = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> TypeIdReflectExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeIdReflectExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation caretCaretLoc,
                                   TypeIdAST* typeId,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> TypeIdReflectExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> TypeIdReflectExpressionAST*;

 protected:
  TypeIdReflectExpressionAST() : ExpressionAST(Kind) {}
};

class ReflectExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ReflectExpression;

  SourceLocation caretCaretLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ReflectExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ReflectExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation caretCaretLoc,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> ReflectExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> ReflectExpressionAST*;

 protected:
  ReflectExpressionAST() : ExpressionAST(Kind) {}
};

class LabelAddressExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::LabelAddressExpression;

  SourceLocation ampAmpLoc;
  SourceLocation identifierLoc;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> LabelAddressExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> LabelAddressExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation ampAmpLoc,
                                   SourceLocation identifierLoc,
                                   const Identifier* identifier,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> LabelAddressExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> LabelAddressExpressionAST*;

 protected:
  LabelAddressExpressionAST() : ExpressionAST(Kind) {}
};

class UnaryExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::UnaryExpression;

  SourceLocation opLoc;
  ExpressionAST* expression = nullptr;
  TokenKind op = TokenKind::T_EOF_SYMBOL;
  FunctionSymbol* symbol = nullptr;
  bool isVirtualDispatch = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> UnaryExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> UnaryExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation opLoc,
                                   ExpressionAST* expression, TokenKind op,
                                   FunctionSymbol* symbol,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type) -> UnaryExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   TokenKind op, FunctionSymbol* symbol,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type) -> UnaryExpressionAST*;

 protected:
  UnaryExpressionAST() : ExpressionAST(Kind) {}
};

class AwaitExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AwaitExpression;

  SourceLocation awaitLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AwaitExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AwaitExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation awaitLoc,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> AwaitExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> AwaitExpressionAST*;

 protected:
  AwaitExpressionAST() : ExpressionAST(Kind) {}
};

class SizeofExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SizeofExpression;

  SourceLocation sizeofLoc;
  ExpressionAST* expression = nullptr;
  std::optional<std::int64_t> value;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SizeofExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SizeofExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation sizeofLoc,
                                   ExpressionAST* expression,
                                   std::optional<std::int64_t> value,
                                   ValueCategory valueCategory,
                                   const Type* type) -> SizeofExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   std::optional<std::int64_t> value,
                                   ValueCategory valueCategory,
                                   const Type* type) -> SizeofExpressionAST*;

 protected:
  SizeofExpressionAST() : ExpressionAST(Kind) {}
};

class SizeofTypeExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SizeofTypeExpression;

  SourceLocation sizeofLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;
  std::optional<std::int64_t> value;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SizeofTypeExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SizeofTypeExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation sizeofLoc,
                                   SourceLocation lparenLoc, TypeIdAST* typeId,
                                   SourceLocation rparenLoc,
                                   std::optional<std::int64_t> value,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> SizeofTypeExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   std::optional<std::int64_t> value,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> SizeofTypeExpressionAST*;

 protected:
  SizeofTypeExpressionAST() : ExpressionAST(Kind) {}
};

class SizeofPackExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SizeofPackExpression;

  SourceLocation sizeofLoc;
  SourceLocation ellipsisLoc;
  SourceLocation lparenLoc;
  SourceLocation identifierLoc;
  SourceLocation rparenLoc;
  const Identifier* identifier = nullptr;
  Symbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SizeofPackExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SizeofPackExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation sizeofLoc, SourceLocation ellipsisLoc,
      SourceLocation lparenLoc, SourceLocation identifierLoc,
      SourceLocation rparenLoc, const Identifier* identifier, Symbol* symbol,
      ValueCategory valueCategory, const Type* type)
      -> SizeofPackExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier,
                                   Symbol* symbol, ValueCategory valueCategory,
                                   const Type* type)
      -> SizeofPackExpressionAST*;

 protected:
  SizeofPackExpressionAST() : ExpressionAST(Kind) {}
};

class AlignofTypeExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AlignofTypeExpression;

  SourceLocation alignofLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AlignofTypeExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AlignofTypeExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation alignofLoc,
                                   SourceLocation lparenLoc, TypeIdAST* typeId,
                                   SourceLocation rparenLoc,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> AlignofTypeExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> AlignofTypeExpressionAST*;

 protected:
  AlignofTypeExpressionAST() : ExpressionAST(Kind) {}
};

class AlignofExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AlignofExpression;

  SourceLocation alignofLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AlignofExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AlignofExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation alignofLoc,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> AlignofExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> AlignofExpressionAST*;

 protected:
  AlignofExpressionAST() : ExpressionAST(Kind) {}
};

class NoexceptExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NoexceptExpression;

  SourceLocation noexceptLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;
  std::optional<bool> value;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NoexceptExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NoexceptExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation noexceptLoc,
                                   SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation rparenLoc,
                                   std::optional<bool> value,
                                   ValueCategory valueCategory,
                                   const Type* type) -> NoexceptExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   std::optional<bool> value,
                                   ValueCategory valueCategory,
                                   const Type* type) -> NoexceptExpressionAST*;

 protected:
  NoexceptExpressionAST() : ExpressionAST(Kind) {}
};

class NewExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NewExpression;

  SourceLocation scopeLoc;
  SourceLocation newLoc;
  NewPlacementAST* newPlacement = nullptr;
  SourceLocation lparenLoc;
  List<SpecifierAST*>* typeSpecifierList = nullptr;
  DeclaratorAST* declarator = nullptr;
  SourceLocation rparenLoc;
  NewInitializerAST* newInitalizer = nullptr;
  const Type* objectType = nullptr;
  FunctionSymbol* constructorSymbol = nullptr;
  FunctionSymbol* symbol = nullptr;
  FunctionSymbol* deallocationFunction = nullptr;
  bool arrayCookieRequired = false;
  bool hasAlignmentArgument = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NewExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NewExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation scopeLoc, SourceLocation newLoc,
      NewPlacementAST* newPlacement, SourceLocation lparenLoc,
      List<SpecifierAST*>* typeSpecifierList, DeclaratorAST* declarator,
      SourceLocation rparenLoc, NewInitializerAST* newInitalizer,
      const Type* objectType, FunctionSymbol* constructorSymbol,
      FunctionSymbol* symbol, FunctionSymbol* deallocationFunction,
      bool arrayCookieRequired, bool hasAlignmentArgument,
      ValueCategory valueCategory, const Type* type) -> NewExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, NewPlacementAST* newPlacement,
      List<SpecifierAST*>* typeSpecifierList, DeclaratorAST* declarator,
      NewInitializerAST* newInitalizer, const Type* objectType,
      FunctionSymbol* constructorSymbol, FunctionSymbol* symbol,
      FunctionSymbol* deallocationFunction, bool arrayCookieRequired,
      bool hasAlignmentArgument, ValueCategory valueCategory, const Type* type)
      -> NewExpressionAST*;

 protected:
  NewExpressionAST() : ExpressionAST(Kind) {}
};

class DeleteExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DeleteExpression;

  SourceLocation scopeLoc;
  SourceLocation deleteLoc;
  SourceLocation lbracketLoc;
  SourceLocation rbracketLoc;
  ExpressionAST* expression = nullptr;
  FunctionSymbol* symbol = nullptr;
  bool arrayCookieRequired = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DeleteExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DeleteExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation scopeLoc, SourceLocation deleteLoc,
      SourceLocation lbracketLoc, SourceLocation rbracketLoc,
      ExpressionAST* expression, FunctionSymbol* symbol,
      bool arrayCookieRequired, ValueCategory valueCategory, const Type* type)
      -> DeleteExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   FunctionSymbol* symbol,
                                   bool arrayCookieRequired,
                                   ValueCategory valueCategory,
                                   const Type* type) -> DeleteExpressionAST*;

 protected:
  DeleteExpressionAST() : ExpressionAST(Kind) {}
};

class CastExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CastExpression;

  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> CastExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> CastExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   TypeIdAST* typeId, SourceLocation rparenLoc,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> CastExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> CastExpressionAST*;

 protected:
  CastExpressionAST() : ExpressionAST(Kind) {}
};

class ImplicitCastExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ImplicitCastExpression;

  ExpressionAST* expression = nullptr;
  ImplicitCastKind castKind = ImplicitCastKind::kIdentity;
  FunctionSymbol* conversionFunction = nullptr;
  bool isVirtualDispatch = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ImplicitCastExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ImplicitCastExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ImplicitCastKind castKind,
                                   FunctionSymbol* conversionFunction,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> ImplicitCastExpressionAST*;

 protected:
  ImplicitCastExpressionAST() : ExpressionAST(Kind) {}
};

class ConstExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConstExpression;

  ExpressionAST* expression = nullptr;
  const ConstValue* constValue = nullptr;
  bool isDeferredImmediateInvocation = false;
  ConstantEvaluationKind evaluationKind = ConstantEvaluationKind::kNone;
  ScopeSymbol* evaluationScope = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConstExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConstExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   const ConstValue* constValue,
                                   bool isDeferredImmediateInvocation,
                                   ConstantEvaluationKind evaluationKind,
                                   ScopeSymbol* evaluationScope,
                                   ValueCategory valueCategory,
                                   const Type* type) -> ConstExpressionAST*;

 protected:
  ConstExpressionAST() : ExpressionAST(Kind) {}
};

class BinaryExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BinaryExpression;

  ExpressionAST* leftExpression = nullptr;
  SourceLocation opLoc;
  ExpressionAST* rightExpression = nullptr;
  TokenKind op = TokenKind::T_EOF_SYMBOL;
  FunctionSymbol* symbol = nullptr;
  bool isVirtualDispatch = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BinaryExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BinaryExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* leftExpression,
                                   SourceLocation opLoc,
                                   ExpressionAST* rightExpression, TokenKind op,
                                   FunctionSymbol* symbol,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type) -> BinaryExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* leftExpression,
                                   ExpressionAST* rightExpression, TokenKind op,
                                   FunctionSymbol* symbol,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type) -> BinaryExpressionAST*;

 protected:
  BinaryExpressionAST() : ExpressionAST(Kind) {}
};

class ConditionalExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConditionalExpression;

  ExpressionAST* condition = nullptr;
  SourceLocation questionLoc;
  ExpressionAST* iftrueExpression = nullptr;
  SourceLocation colonLoc;
  ExpressionAST* iffalseExpression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConditionalExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConditionalExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* condition, SourceLocation questionLoc,
      ExpressionAST* iftrueExpression, SourceLocation colonLoc,
      ExpressionAST* iffalseExpression, ValueCategory valueCategory,
      const Type* type) -> ConditionalExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* condition,
                                   ExpressionAST* iftrueExpression,
                                   ExpressionAST* iffalseExpression,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> ConditionalExpressionAST*;

 protected:
  ConditionalExpressionAST() : ExpressionAST(Kind) {}
};

class YieldExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::YieldExpression;

  SourceLocation yieldLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> YieldExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> YieldExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation yieldLoc,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> YieldExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> YieldExpressionAST*;

 protected:
  YieldExpressionAST() : ExpressionAST(Kind) {}
};

class ThrowExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ThrowExpression;

  SourceLocation throwLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ThrowExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ThrowExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation throwLoc,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> ThrowExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> ThrowExpressionAST*;

 protected:
  ThrowExpressionAST() : ExpressionAST(Kind) {}
};

class AssignmentExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AssignmentExpression;

  ExpressionAST* leftExpression = nullptr;
  SourceLocation opLoc;
  ExpressionAST* rightExpression = nullptr;
  TokenKind op = TokenKind::T_EOF_SYMBOL;
  FunctionSymbol* symbol = nullptr;
  bool isVirtualDispatch = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AssignmentExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AssignmentExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* leftExpression, SourceLocation opLoc,
      ExpressionAST* rightExpression, TokenKind op, FunctionSymbol* symbol,
      bool isVirtualDispatch, ValueCategory valueCategory, const Type* type)
      -> AssignmentExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* leftExpression,
                                   ExpressionAST* rightExpression, TokenKind op,
                                   FunctionSymbol* symbol,
                                   bool isVirtualDispatch,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> AssignmentExpressionAST*;

 protected:
  AssignmentExpressionAST() : ExpressionAST(Kind) {}
};

class TargetExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TargetExpression;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TargetExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TargetExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ValueCategory valueCategory,
                                   const Type* type) -> TargetExpressionAST*;

 protected:
  TargetExpressionAST() : ExpressionAST(Kind) {}
};

class RightExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::RightExpression;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> RightExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> RightExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ValueCategory valueCategory,
                                   const Type* type) -> RightExpressionAST*;

 protected:
  RightExpressionAST() : ExpressionAST(Kind) {}
};

class CompoundAssignmentExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CompoundAssignmentExpression;

  ExpressionAST* targetExpression = nullptr;
  SourceLocation opLoc;
  ExpressionAST* leftExpression = nullptr;
  ExpressionAST* rightExpression = nullptr;
  ExpressionAST* adjustExpression = nullptr;
  TokenKind op = TokenKind::T_EOF_SYMBOL;
  FunctionSymbol* symbol = nullptr;
  bool isVirtualDispatch = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> CompoundAssignmentExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> CompoundAssignmentExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* targetExpression, SourceLocation opLoc,
      ExpressionAST* leftExpression, ExpressionAST* rightExpression,
      ExpressionAST* adjustExpression, TokenKind op, FunctionSymbol* symbol,
      bool isVirtualDispatch, ValueCategory valueCategory, const Type* type)
      -> CompoundAssignmentExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ExpressionAST* targetExpression,
      ExpressionAST* leftExpression, ExpressionAST* rightExpression,
      ExpressionAST* adjustExpression, TokenKind op, FunctionSymbol* symbol,
      bool isVirtualDispatch, ValueCategory valueCategory, const Type* type)
      -> CompoundAssignmentExpressionAST*;

 protected:
  CompoundAssignmentExpressionAST() : ExpressionAST(Kind) {}
};

class PackExpansionExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PackExpansionExpression;

  ExpressionAST* expression = nullptr;
  SourceLocation ellipsisLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> PackExpansionExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> PackExpansionExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   SourceLocation ellipsisLoc,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> PackExpansionExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> PackExpansionExpressionAST*;

 protected:
  PackExpansionExpressionAST() : ExpressionAST(Kind) {}
};

class DesignatedInitializerClauseAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DesignatedInitializerClause;

  List<DesignatorAST*>* designatorList = nullptr;
  ExpressionAST* initializer = nullptr;
  FunctionSymbol* constructorSymbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> DesignatedInitializerClauseAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> DesignatedInitializerClauseAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<DesignatorAST*>* designatorList,
                                   ExpressionAST* initializer,
                                   FunctionSymbol* constructorSymbol,
                                   ValueCategory valueCategory,
                                   const Type* type)
      -> DesignatedInitializerClauseAST*;

 protected:
  DesignatedInitializerClauseAST() : ExpressionAST(Kind) {}
};

class TypeTraitExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeTraitExpression;

  SourceLocation typeTraitLoc;
  SourceLocation lparenLoc;
  List<TypeIdAST*>* typeIdList = nullptr;
  SourceLocation rparenLoc;
  BuiltinTypeTraitKind typeTrait = BuiltinTypeTraitKind::T_NONE;
  std::optional<std::int64_t> value;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeTraitExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeTraitExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation typeTraitLoc, SourceLocation lparenLoc,
      List<TypeIdAST*>* typeIdList, SourceLocation rparenLoc,
      BuiltinTypeTraitKind typeTrait, std::optional<std::int64_t> value,
      ValueCategory valueCategory, const Type* type) -> TypeTraitExpressionAST*;

  [[nodiscard]] static auto create(Arena* arena, List<TypeIdAST*>* typeIdList,
                                   BuiltinTypeTraitKind typeTrait,
                                   std::optional<std::int64_t> value,
                                   ValueCategory valueCategory,
                                   const Type* type) -> TypeTraitExpressionAST*;

 protected:
  TypeTraitExpressionAST() : ExpressionAST(Kind) {}
};

class ConditionExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConditionExpression;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<SpecifierAST*>* declSpecifierList = nullptr;
  DeclaratorAST* declarator = nullptr;
  ExpressionAST* initializer = nullptr;
  VariableSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConditionExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConditionExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      List<SpecifierAST*>* declSpecifierList, DeclaratorAST* declarator,
      ExpressionAST* initializer, VariableSymbol* symbol,
      ValueCategory valueCategory, const Type* type) -> ConditionExpressionAST*;

 protected:
  ConditionExpressionAST() : ExpressionAST(Kind) {}
};

class EqualInitializerAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::EqualInitializer;

  SourceLocation equalLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> EqualInitializerAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> EqualInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation equalLoc,
                                   ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> EqualInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ValueCategory valueCategory,
                                   const Type* type) -> EqualInitializerAST*;

 protected:
  EqualInitializerAST() : ExpressionAST(Kind) {}
};

class BracedInitListAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BracedInitList;

  SourceLocation lbraceLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation commaLoc;
  SourceLocation rbraceLoc;
  VariableSymbol* implicitElement = nullptr;
  InitializerInfo initialization;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BracedInitListAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BracedInitListAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lbraceLoc,
                                   List<ExpressionAST*>* expressionList,
                                   SourceLocation commaLoc,
                                   SourceLocation rbraceLoc,
                                   VariableSymbol* implicitElement,
                                   InitializerInfo initialization,
                                   ValueCategory valueCategory,
                                   const Type* type) -> BracedInitListAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<ExpressionAST*>* expressionList,
                                   VariableSymbol* implicitElement,
                                   InitializerInfo initialization,
                                   ValueCategory valueCategory,
                                   const Type* type) -> BracedInitListAST*;

 protected:
  BracedInitListAST() : ExpressionAST(Kind) {}
};

class ParenInitializerAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ParenInitializer;

  SourceLocation lparenLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation rparenLoc;
  InitializerInfo initialization;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ParenInitializerAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ParenInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   List<ExpressionAST*>* expressionList,
                                   SourceLocation rparenLoc,
                                   InitializerInfo initialization,
                                   ValueCategory valueCategory,
                                   const Type* type) -> ParenInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<ExpressionAST*>* expressionList,
                                   InitializerInfo initialization,
                                   ValueCategory valueCategory,
                                   const Type* type) -> ParenInitializerAST*;

 protected:
  ParenInitializerAST() : ExpressionAST(Kind) {}
};

class ThreeWayComparisonExpressionAST final : public ExpressionAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ThreeWayComparisonExpression;

  BinaryExpressionAST* comparison = nullptr;
  Symbol* lessResult = nullptr;
  Symbol* equalResult = nullptr;
  Symbol* greaterResult = nullptr;
  Symbol* unorderedResult = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ThreeWayComparisonExpressionAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> ThreeWayComparisonExpressionAST*;

  [[nodiscard]] static auto create(
      Arena* arena, BinaryExpressionAST* comparison, Symbol* lessResult,
      Symbol* equalResult, Symbol* greaterResult, Symbol* unorderedResult,
      ValueCategory valueCategory, const Type* type)
      -> ThreeWayComparisonExpressionAST*;

 protected:
  ThreeWayComparisonExpressionAST() : ExpressionAST(Kind) {}
};

class DefaultGenericAssociationAST final : public GenericAssociationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DefaultGenericAssociation;

  SourceLocation defaultLoc;
  SourceLocation colonLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> DefaultGenericAssociationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> DefaultGenericAssociationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation defaultLoc,
                                   SourceLocation colonLoc,
                                   ExpressionAST* expression)
      -> DefaultGenericAssociationAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression)
      -> DefaultGenericAssociationAST*;

 protected:
  DefaultGenericAssociationAST() : GenericAssociationAST(Kind) {}
};

class TypeGenericAssociationAST final : public GenericAssociationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeGenericAssociation;

  TypeIdAST* typeId = nullptr;
  SourceLocation colonLoc;
  ExpressionAST* expression = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeGenericAssociationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeGenericAssociationAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   SourceLocation colonLoc,
                                   ExpressionAST* expression)
      -> TypeGenericAssociationAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   ExpressionAST* expression)
      -> TypeGenericAssociationAST*;

 protected:
  TypeGenericAssociationAST() : GenericAssociationAST(Kind) {}
};

class DotDesignatorAST final : public DesignatorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DotDesignator;

  SourceLocation dotLoc;
  SourceLocation identifierLoc;
  const Identifier* identifier = nullptr;
  FieldSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DotDesignatorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DotDesignatorAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation dotLoc,
                                   SourceLocation identifierLoc,
                                   const Identifier* identifier,
                                   FieldSymbol* symbol) -> DotDesignatorAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier,
                                   FieldSymbol* symbol) -> DotDesignatorAST*;

 protected:
  DotDesignatorAST() : DesignatorAST(Kind) {}
};

class SubscriptDesignatorAST final : public DesignatorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SubscriptDesignator;

  SourceLocation lbracketLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation ellipsisLoc;
  ExpressionAST* upperExpression = nullptr;
  SourceLocation rbracketLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SubscriptDesignatorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SubscriptDesignatorAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lbracketLoc,
                                   ExpressionAST* expression,
                                   SourceLocation ellipsisLoc,
                                   ExpressionAST* upperExpression,
                                   SourceLocation rbracketLoc)
      -> SubscriptDesignatorAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ExpressionAST* upperExpression)
      -> SubscriptDesignatorAST*;

 protected:
  SubscriptDesignatorAST() : DesignatorAST(Kind) {}
};

class TemplateTypeParameterAST final : public TemplateParameterAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TemplateTypeParameter;

  SourceLocation templateLoc;
  SourceLocation lessLoc;
  List<TemplateParameterAST*>* templateParameterList = nullptr;
  SourceLocation greaterLoc;
  RequiresClauseAST* requiresClause = nullptr;
  SourceLocation classKeyLoc;
  SourceLocation ellipsisLoc;
  SourceLocation identifierLoc;
  SourceLocation equalLoc;
  IdExpressionAST* idExpression = nullptr;
  const Identifier* identifier = nullptr;
  bool isPack = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TemplateTypeParameterAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TemplateTypeParameterAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation templateLoc, SourceLocation lessLoc,
      List<TemplateParameterAST*>* templateParameterList,
      SourceLocation greaterLoc, RequiresClauseAST* requiresClause,
      SourceLocation classKeyLoc, SourceLocation ellipsisLoc,
      SourceLocation identifierLoc, SourceLocation equalLoc,
      IdExpressionAST* idExpression, const Identifier* identifier, bool isPack,
      Symbol* symbol, int depth, int index) -> TemplateTypeParameterAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<TemplateParameterAST*>* templateParameterList,
      RequiresClauseAST* requiresClause, IdExpressionAST* idExpression,
      const Identifier* identifier, bool isPack, Symbol* symbol, int depth,
      int index) -> TemplateTypeParameterAST*;

 protected:
  TemplateTypeParameterAST() : TemplateParameterAST(Kind) {}
};

class NonTypeTemplateParameterAST final : public TemplateParameterAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NonTypeTemplateParameter;

  ParameterDeclarationAST* declaration = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> NonTypeTemplateParameterAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> NonTypeTemplateParameterAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   ParameterDeclarationAST* declaration,
                                   Symbol* symbol, int depth, int index)
      -> NonTypeTemplateParameterAST*;

 protected:
  NonTypeTemplateParameterAST() : TemplateParameterAST(Kind) {}
};

class TypenameTypeParameterAST final : public TemplateParameterAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypenameTypeParameter;

  SourceLocation classKeyLoc;
  SourceLocation ellipsisLoc;
  SourceLocation identifierLoc;
  SourceLocation equalLoc;
  TypeIdAST* typeId = nullptr;
  const Identifier* identifier = nullptr;
  bool isPack = false;
  bool isSynthesized = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypenameTypeParameterAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypenameTypeParameterAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation classKeyLoc, SourceLocation ellipsisLoc,
      SourceLocation identifierLoc, SourceLocation equalLoc, TypeIdAST* typeId,
      const Identifier* identifier, bool isPack, bool isSynthesized,
      Symbol* symbol, int depth, int index) -> TypenameTypeParameterAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   const Identifier* identifier, bool isPack,
                                   bool isSynthesized, Symbol* symbol,
                                   int depth, int index)
      -> TypenameTypeParameterAST*;

 protected:
  TypenameTypeParameterAST() : TemplateParameterAST(Kind) {}
};

class ConstraintTypeParameterAST final : public TemplateParameterAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConstraintTypeParameter;

  TypeConstraintAST* typeConstraint = nullptr;
  SourceLocation ellipsisLoc;
  SourceLocation identifierLoc;
  SourceLocation equalLoc;
  TypeIdAST* typeId = nullptr;
  const Identifier* identifier = nullptr;
  bool isSynthesized = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ConstraintTypeParameterAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConstraintTypeParameterAST*;

  [[nodiscard]] static auto create(
      Arena* arena, TypeConstraintAST* typeConstraint,
      SourceLocation ellipsisLoc, SourceLocation identifierLoc,
      SourceLocation equalLoc, TypeIdAST* typeId, const Identifier* identifier,
      bool isSynthesized, Symbol* symbol, int depth, int index)
      -> ConstraintTypeParameterAST*;

  [[nodiscard]] static auto create(
      Arena* arena, TypeConstraintAST* typeConstraint, TypeIdAST* typeId,
      const Identifier* identifier, bool isSynthesized, Symbol* symbol,
      int depth, int index) -> ConstraintTypeParameterAST*;

 protected:
  ConstraintTypeParameterAST() : TemplateParameterAST(Kind) {}
};

class TypedefSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypedefSpecifier;

  SourceLocation typedefLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypedefSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypedefSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation typedefLoc)
      -> TypedefSpecifierAST*;

 protected:
  TypedefSpecifierAST() : SpecifierAST(Kind) {}
};

class FriendSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::FriendSpecifier;

  SourceLocation friendLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> FriendSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> FriendSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation friendLoc)
      -> FriendSpecifierAST*;

 protected:
  FriendSpecifierAST() : SpecifierAST(Kind) {}
};

class ConstevalSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConstevalSpecifier;

  SourceLocation constevalLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConstevalSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConstevalSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation constevalLoc)
      -> ConstevalSpecifierAST*;

 protected:
  ConstevalSpecifierAST() : SpecifierAST(Kind) {}
};

class ConstinitSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConstinitSpecifier;

  SourceLocation constinitLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConstinitSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConstinitSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation constinitLoc)
      -> ConstinitSpecifierAST*;

 protected:
  ConstinitSpecifierAST() : SpecifierAST(Kind) {}
};

class ConstexprSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConstexprSpecifier;

  SourceLocation constexprLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConstexprSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConstexprSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation constexprLoc)
      -> ConstexprSpecifierAST*;

 protected:
  ConstexprSpecifierAST() : SpecifierAST(Kind) {}
};

class InlineSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::InlineSpecifier;

  SourceLocation inlineLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> InlineSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> InlineSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation inlineLoc)
      -> InlineSpecifierAST*;

 protected:
  InlineSpecifierAST() : SpecifierAST(Kind) {}
};

class NoreturnSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NoreturnSpecifier;

  SourceLocation noreturnLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NoreturnSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NoreturnSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation noreturnLoc)
      -> NoreturnSpecifierAST*;

 protected:
  NoreturnSpecifierAST() : SpecifierAST(Kind) {}
};

class StaticSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::StaticSpecifier;

  SourceLocation staticLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> StaticSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> StaticSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation staticLoc)
      -> StaticSpecifierAST*;

 protected:
  StaticSpecifierAST() : SpecifierAST(Kind) {}
};

class ExternSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ExternSpecifier;

  SourceLocation externLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ExternSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ExternSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation externLoc)
      -> ExternSpecifierAST*;

 protected:
  ExternSpecifierAST() : SpecifierAST(Kind) {}
};

class RegisterSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::RegisterSpecifier;

  SourceLocation registerLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> RegisterSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> RegisterSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation registerLoc)
      -> RegisterSpecifierAST*;

 protected:
  RegisterSpecifierAST() : SpecifierAST(Kind) {}
};

class ThreadLocalSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ThreadLocalSpecifier;

  SourceLocation threadLocalLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ThreadLocalSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ThreadLocalSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation threadLocalLoc)
      -> ThreadLocalSpecifierAST*;

 protected:
  ThreadLocalSpecifierAST() : SpecifierAST(Kind) {}
};

class ThreadSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ThreadSpecifier;

  SourceLocation threadLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ThreadSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ThreadSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation threadLoc)
      -> ThreadSpecifierAST*;

 protected:
  ThreadSpecifierAST() : SpecifierAST(Kind) {}
};

class MutableSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::MutableSpecifier;

  SourceLocation mutableLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> MutableSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> MutableSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation mutableLoc)
      -> MutableSpecifierAST*;

 protected:
  MutableSpecifierAST() : SpecifierAST(Kind) {}
};

class VirtualSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::VirtualSpecifier;

  SourceLocation virtualLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> VirtualSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> VirtualSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation virtualLoc)
      -> VirtualSpecifierAST*;

 protected:
  VirtualSpecifierAST() : SpecifierAST(Kind) {}
};

class ExplicitSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ExplicitSpecifier;

  SourceLocation explicitLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ExplicitSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ExplicitSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation explicitLoc,
                                   SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation rparenLoc)
      -> ExplicitSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression)
      -> ExplicitSpecifierAST*;

 protected:
  ExplicitSpecifierAST() : SpecifierAST(Kind) {}
};

class AutoTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AutoTypeSpecifier;

  SourceLocation autoLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AutoTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AutoTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation autoLoc)
      -> AutoTypeSpecifierAST*;

 protected:
  AutoTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class VoidTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::VoidTypeSpecifier;

  SourceLocation voidLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> VoidTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> VoidTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation voidLoc)
      -> VoidTypeSpecifierAST*;

 protected:
  VoidTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class SizeTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SizeTypeSpecifier;

  SourceLocation specifierLoc;
  TokenKind specifier = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SizeTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SizeTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation specifierLoc,
                                   TokenKind specifier)
      -> SizeTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind specifier)
      -> SizeTypeSpecifierAST*;

 protected:
  SizeTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class SignTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SignTypeSpecifier;

  SourceLocation specifierLoc;
  TokenKind specifier = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SignTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SignTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation specifierLoc,
                                   TokenKind specifier)
      -> SignTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind specifier)
      -> SignTypeSpecifierAST*;

 protected:
  SignTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class BuiltinTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BuiltinTypeSpecifier;

  SourceLocation specifierLoc;
  TokenKind specifier = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BuiltinTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BuiltinTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation specifierLoc,
                                   TokenKind specifier)
      -> BuiltinTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind specifier)
      -> BuiltinTypeSpecifierAST*;

 protected:
  BuiltinTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class UnaryBuiltinTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::UnaryBuiltinTypeSpecifier;

  SourceLocation builtinLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;
  UnaryBuiltinTypeKind builtinKind = UnaryBuiltinTypeKind::T_NONE;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> UnaryBuiltinTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> UnaryBuiltinTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation builtinLoc,
                                   SourceLocation lparenLoc, TypeIdAST* typeId,
                                   SourceLocation rparenLoc,
                                   UnaryBuiltinTypeKind builtinKind)
      -> UnaryBuiltinTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId,
                                   UnaryBuiltinTypeKind builtinKind)
      -> UnaryBuiltinTypeSpecifierAST*;

 protected:
  UnaryBuiltinTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class BinaryBuiltinTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BinaryBuiltinTypeSpecifier;

  SourceLocation builtinLoc;
  SourceLocation lparenLoc;
  TypeIdAST* leftTypeId = nullptr;
  SourceLocation commaLoc;
  TypeIdAST* rightTypeId = nullptr;
  SourceLocation rparenLoc;
  BinaryBuiltinTypeKind builtinKind = BinaryBuiltinTypeKind::T_NONE;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> BinaryBuiltinTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> BinaryBuiltinTypeSpecifierAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation builtinLoc, SourceLocation lparenLoc,
      TypeIdAST* leftTypeId, SourceLocation commaLoc, TypeIdAST* rightTypeId,
      SourceLocation rparenLoc, BinaryBuiltinTypeKind builtinKind)
      -> BinaryBuiltinTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* leftTypeId,
                                   TypeIdAST* rightTypeId,
                                   BinaryBuiltinTypeKind builtinKind)
      -> BinaryBuiltinTypeSpecifierAST*;

 protected:
  BinaryBuiltinTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class IntegralTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::IntegralTypeSpecifier;

  SourceLocation specifierLoc;
  TokenKind specifier = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> IntegralTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> IntegralTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation specifierLoc,
                                   TokenKind specifier)
      -> IntegralTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind specifier)
      -> IntegralTypeSpecifierAST*;

 protected:
  IntegralTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class FloatingPointTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::FloatingPointTypeSpecifier;

  SourceLocation specifierLoc;
  TokenKind specifier = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> FloatingPointTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> FloatingPointTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation specifierLoc,
                                   TokenKind specifier)
      -> FloatingPointTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind specifier)
      -> FloatingPointTypeSpecifierAST*;

 protected:
  FloatingPointTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class ComplexTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ComplexTypeSpecifier;

  SourceLocation complexLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ComplexTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ComplexTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation complexLoc)
      -> ComplexTypeSpecifierAST*;

 protected:
  ComplexTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class NamedTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NamedTypeSpecifier;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation templateLoc;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  bool isTemplateIntroduced = false;
  Symbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NamedTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NamedTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SourceLocation templateLoc,
                                   UnqualifiedIdAST* unqualifiedId,
                                   bool isTemplateIntroduced, Symbol* symbol)
      -> NamedTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   bool isTemplateIntroduced, Symbol* symbol)
      -> NamedTypeSpecifierAST*;

 protected:
  NamedTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class AtomicTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AtomicTypeSpecifier;

  SourceLocation atomicLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AtomicTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AtomicTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation atomicLoc,
                                   SourceLocation lparenLoc, TypeIdAST* typeId,
                                   SourceLocation rparenLoc)
      -> AtomicTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId)
      -> AtomicTypeSpecifierAST*;

 protected:
  AtomicTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class BitIntTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BitIntTypeSpecifier;

  SourceLocation bitintLoc;
  SourceLocation lparenLoc;
  ExpressionAST* sizeExpression = nullptr;
  SourceLocation rparenLoc;
  int bitCount = 0;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BitIntTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BitIntTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation bitintLoc,
                                   SourceLocation lparenLoc,
                                   ExpressionAST* sizeExpression,
                                   SourceLocation rparenLoc, int bitCount)
      -> BitIntTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* sizeExpression,
                                   int bitCount) -> BitIntTypeSpecifierAST*;

 protected:
  BitIntTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class UnderlyingTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::UnderlyingTypeSpecifier;

  SourceLocation underlyingTypeLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> UnderlyingTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> UnderlyingTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   SourceLocation underlyingTypeLoc,
                                   SourceLocation lparenLoc, TypeIdAST* typeId,
                                   SourceLocation rparenLoc)
      -> UnderlyingTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId)
      -> UnderlyingTypeSpecifierAST*;

 protected:
  UnderlyingTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class PackIndexTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PackIndexTypeSpecifier;

  NamedTypeSpecifierAST* packSpecifier = nullptr;
  SourceLocation ellipsisLoc;
  SourceLocation lbracketLoc;
  ExpressionAST* indexExpression = nullptr;
  SourceLocation rbracketLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> PackIndexTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> PackIndexTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NamedTypeSpecifierAST* packSpecifier,
                                   SourceLocation ellipsisLoc,
                                   SourceLocation lbracketLoc,
                                   ExpressionAST* indexExpression,
                                   SourceLocation rbracketLoc)
      -> PackIndexTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NamedTypeSpecifierAST* packSpecifier,
                                   ExpressionAST* indexExpression)
      -> PackIndexTypeSpecifierAST*;

 protected:
  PackIndexTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class ElaboratedTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ElaboratedTypeSpecifier;

  SourceLocation classLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation templateLoc;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  TokenKind classKey = TokenKind::T_EOF_SYMBOL;
  bool isTemplateIntroduced = false;
  Symbol* symbol = nullptr;
  ClassSymbol* declaredSymbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ElaboratedTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ElaboratedTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation classLoc,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SourceLocation templateLoc,
                                   UnqualifiedIdAST* unqualifiedId,
                                   TokenKind classKey,
                                   bool isTemplateIntroduced, Symbol* symbol,
                                   ClassSymbol* declaredSymbol)
      -> ElaboratedTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   TokenKind classKey,
                                   bool isTemplateIntroduced, Symbol* symbol,
                                   ClassSymbol* declaredSymbol)
      -> ElaboratedTypeSpecifierAST*;

 protected:
  ElaboratedTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class DecltypeAutoSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DecltypeAutoSpecifier;

  SourceLocation decltypeLoc;
  SourceLocation lparenLoc;
  SourceLocation autoLoc;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DecltypeAutoSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DecltypeAutoSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation decltypeLoc,
                                   SourceLocation lparenLoc,
                                   SourceLocation autoLoc,
                                   SourceLocation rparenLoc)
      -> DecltypeAutoSpecifierAST*;

 protected:
  DecltypeAutoSpecifierAST() : SpecifierAST(Kind) {}
};

class DecltypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DecltypeSpecifier;

  SourceLocation decltypeLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;
  const Type* type = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DecltypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DecltypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation decltypeLoc,
                                   SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation rparenLoc, const Type* type)
      -> DecltypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   const Type* type) -> DecltypeSpecifierAST*;

 protected:
  DecltypeSpecifierAST() : SpecifierAST(Kind) {}
};

class PlaceholderTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PlaceholderTypeSpecifier;

  TypeConstraintAST* typeConstraint = nullptr;
  SpecifierAST* specifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> PlaceholderTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> PlaceholderTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   TypeConstraintAST* typeConstraint,
                                   SpecifierAST* specifier)
      -> PlaceholderTypeSpecifierAST*;

 protected:
  PlaceholderTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class ConstQualifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConstQualifier;

  SourceLocation constLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConstQualifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConstQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation constLoc)
      -> ConstQualifierAST*;

 protected:
  ConstQualifierAST() : SpecifierAST(Kind) {}
};

class VolatileQualifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::VolatileQualifier;

  SourceLocation volatileLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> VolatileQualifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> VolatileQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation volatileLoc)
      -> VolatileQualifierAST*;

 protected:
  VolatileQualifierAST() : SpecifierAST(Kind) {}
};

class AtomicQualifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AtomicQualifier;

  SourceLocation atomicLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AtomicQualifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AtomicQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation atomicLoc)
      -> AtomicQualifierAST*;

 protected:
  AtomicQualifierAST() : SpecifierAST(Kind) {}
};

class RestrictQualifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::RestrictQualifier;

  SourceLocation restrictLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> RestrictQualifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> RestrictQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation restrictLoc)
      -> RestrictQualifierAST*;

 protected:
  RestrictQualifierAST() : SpecifierAST(Kind) {}
};

class NullabilityQualifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NullabilityQualifier;

  SourceLocation nullabilityLoc;
  TokenKind nullability = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NullabilityQualifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NullabilityQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation nullabilityLoc,
                                   TokenKind nullability)
      -> NullabilityQualifierAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind nullability)
      -> NullabilityQualifierAST*;

 protected:
  NullabilityQualifierAST() : SpecifierAST(Kind) {}
};

class OpaqueEnumSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::OpaqueEnumSpecifier;

  OpaqueEnumDeclarationAST* declaration = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> OpaqueEnumSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> OpaqueEnumSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   OpaqueEnumDeclarationAST* declaration)
      -> OpaqueEnumSpecifierAST*;

 protected:
  OpaqueEnumSpecifierAST() : SpecifierAST(Kind) {}
};

class EnumSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::EnumSpecifier;

  SourceLocation enumLoc;
  SourceLocation classLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  NameIdAST* unqualifiedId = nullptr;
  SourceLocation colonLoc;
  List<SpecifierAST*>* typeSpecifierList = nullptr;
  SourceLocation lbraceLoc;
  List<EnumeratorAST*>* enumeratorList = nullptr;
  SourceLocation commaLoc;
  SourceLocation rbraceLoc;
  Symbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> EnumSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> EnumSpecifierAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation enumLoc, SourceLocation classLoc,
      List<AttributeSpecifierAST*>* attributeList,
      NestedNameSpecifierAST* nestedNameSpecifier, NameIdAST* unqualifiedId,
      SourceLocation colonLoc, List<SpecifierAST*>* typeSpecifierList,
      SourceLocation lbraceLoc, List<EnumeratorAST*>* enumeratorList,
      SourceLocation commaLoc, SourceLocation rbraceLoc, Symbol* symbol)
      -> EnumSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   NameIdAST* unqualifiedId,
                                   List<SpecifierAST*>* typeSpecifierList,
                                   List<EnumeratorAST*>* enumeratorList,
                                   Symbol* symbol) -> EnumSpecifierAST*;

 protected:
  EnumSpecifierAST() : SpecifierAST(Kind) {}
};

class ClassSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ClassSpecifier;

  SourceLocation classLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  SourceLocation finalLoc;
  SourceLocation colonLoc;
  List<BaseSpecifierAST*>* baseSpecifierList = nullptr;
  SourceLocation lbraceLoc;
  List<DeclarationAST*>* declarationList = nullptr;
  SourceLocation rbraceLoc;
  List<AttributeSpecifierAST*>* trailingAttributeList = nullptr;
  TokenKind classKey = TokenKind::T_EOF_SYMBOL;
  ClassSymbol* symbol = nullptr;
  bool isFinal = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ClassSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ClassSpecifierAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation classLoc,
      List<AttributeSpecifierAST*>* attributeList,
      NestedNameSpecifierAST* nestedNameSpecifier,
      UnqualifiedIdAST* unqualifiedId, SourceLocation finalLoc,
      SourceLocation colonLoc, List<BaseSpecifierAST*>* baseSpecifierList,
      SourceLocation lbraceLoc, List<DeclarationAST*>* declarationList,
      SourceLocation rbraceLoc,
      List<AttributeSpecifierAST*>* trailingAttributeList, TokenKind classKey,
      ClassSymbol* symbol, bool isFinal) -> ClassSpecifierAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<AttributeSpecifierAST*>* attributeList,
      NestedNameSpecifierAST* nestedNameSpecifier,
      UnqualifiedIdAST* unqualifiedId,
      List<BaseSpecifierAST*>* baseSpecifierList,
      List<DeclarationAST*>* declarationList,
      List<AttributeSpecifierAST*>* trailingAttributeList, TokenKind classKey,
      ClassSymbol* symbol, bool isFinal) -> ClassSpecifierAST*;

 protected:
  ClassSpecifierAST() : SpecifierAST(Kind) {}
};

class TypenameSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypenameSpecifier;

  SourceLocation typenameLoc;
  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation templateLoc;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  bool isTemplateIntroduced = false;
  Symbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypenameSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypenameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation typenameLoc,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SourceLocation templateLoc,
                                   UnqualifiedIdAST* unqualifiedId,
                                   bool isTemplateIntroduced, Symbol* symbol)
      -> TypenameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   bool isTemplateIntroduced, Symbol* symbol)
      -> TypenameSpecifierAST*;

 protected:
  TypenameSpecifierAST() : SpecifierAST(Kind) {}
};

class SplicerTypeSpecifierAST final : public SpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SplicerTypeSpecifier;

  SourceLocation typenameLoc;
  SplicerAST* splicer = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SplicerTypeSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SplicerTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation typenameLoc,
                                   SplicerAST* splicer)
      -> SplicerTypeSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SplicerAST* splicer)
      -> SplicerTypeSpecifierAST*;

 protected:
  SplicerTypeSpecifierAST() : SpecifierAST(Kind) {}
};

class PointerOperatorAST final : public PtrOperatorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PointerOperator;

  SourceLocation starLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<SpecifierAST*>* cvQualifierList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> PointerOperatorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> PointerOperatorAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation starLoc,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* cvQualifierList)
      -> PointerOperatorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* cvQualifierList)
      -> PointerOperatorAST*;

 protected:
  PointerOperatorAST() : PtrOperatorAST(Kind) {}
};

class ReferenceOperatorAST final : public PtrOperatorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ReferenceOperator;

  SourceLocation refLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation restrictLoc;
  TokenKind refOp = TokenKind::T_EOF_SYMBOL;
  bool isRestrict = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ReferenceOperatorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ReferenceOperatorAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation refLoc,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   SourceLocation restrictLoc, TokenKind refOp,
                                   bool isRestrict) -> ReferenceOperatorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   TokenKind refOp, bool isRestrict)
      -> ReferenceOperatorAST*;

 protected:
  ReferenceOperatorAST() : PtrOperatorAST(Kind) {}
};

class PtrToMemberOperatorAST final : public PtrOperatorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PtrToMemberOperator;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation starLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<SpecifierAST*>* cvQualifierList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> PtrToMemberOperatorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> PtrToMemberOperatorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SourceLocation starLoc,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* cvQualifierList)
      -> PtrToMemberOperatorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* cvQualifierList)
      -> PtrToMemberOperatorAST*;

 protected:
  PtrToMemberOperatorAST() : PtrOperatorAST(Kind) {}
};

class BlockPointerOperatorAST final : public PtrOperatorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BlockPointerOperator;

  SourceLocation caretLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<SpecifierAST*>* cvQualifierList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BlockPointerOperatorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BlockPointerOperatorAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation caretLoc,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* cvQualifierList)
      -> BlockPointerOperatorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* cvQualifierList)
      -> BlockPointerOperatorAST*;

 protected:
  BlockPointerOperatorAST() : PtrOperatorAST(Kind) {}
};

class BitfieldDeclaratorAST final : public CoreDeclaratorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BitfieldDeclarator;

  NameIdAST* unqualifiedId = nullptr;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  SourceLocation colonLoc;
  ExpressionAST* sizeExpression = nullptr;
  List<AttributeSpecifierAST*>* trailingAttributeList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BitfieldDeclaratorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BitfieldDeclaratorAST*;

  [[nodiscard]] static auto create(
      Arena* arena, NameIdAST* unqualifiedId,
      List<AttributeSpecifierAST*>* attributeList, SourceLocation colonLoc,
      ExpressionAST* sizeExpression,
      List<AttributeSpecifierAST*>* trailingAttributeList)
      -> BitfieldDeclaratorAST*;

  [[nodiscard]] static auto create(
      Arena* arena, NameIdAST* unqualifiedId,
      List<AttributeSpecifierAST*>* attributeList,
      ExpressionAST* sizeExpression,
      List<AttributeSpecifierAST*>* trailingAttributeList)
      -> BitfieldDeclaratorAST*;

 protected:
  BitfieldDeclaratorAST() : CoreDeclaratorAST(Kind) {}
};

class ParameterPackAST final : public CoreDeclaratorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ParameterPack;

  SourceLocation ellipsisLoc;
  CoreDeclaratorAST* coreDeclarator = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ParameterPackAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ParameterPackAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation ellipsisLoc,
                                   CoreDeclaratorAST* coreDeclarator)
      -> ParameterPackAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   CoreDeclaratorAST* coreDeclarator)
      -> ParameterPackAST*;

 protected:
  ParameterPackAST() : CoreDeclaratorAST(Kind) {}
};

class IdDeclaratorAST final : public CoreDeclaratorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::IdDeclarator;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation templateLoc;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  bool isTemplateIntroduced = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> IdDeclaratorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> IdDeclaratorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SourceLocation templateLoc,
                                   UnqualifiedIdAST* unqualifiedId,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   bool isTemplateIntroduced)
      -> IdDeclaratorAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   bool isTemplateIntroduced)
      -> IdDeclaratorAST*;

 protected:
  IdDeclaratorAST() : CoreDeclaratorAST(Kind) {}
};

class NestedDeclaratorAST final : public CoreDeclaratorAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NestedDeclarator;

  SourceLocation lparenLoc;
  DeclaratorAST* declarator = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NestedDeclaratorAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NestedDeclaratorAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   DeclaratorAST* declarator,
                                   SourceLocation rparenLoc)
      -> NestedDeclaratorAST*;

  [[nodiscard]] static auto create(Arena* arena, DeclaratorAST* declarator)
      -> NestedDeclaratorAST*;

 protected:
  NestedDeclaratorAST() : CoreDeclaratorAST(Kind) {}
};

class FunctionDeclaratorChunkAST final : public DeclaratorChunkAST {
 public:
  static constexpr ASTKind Kind = ASTKind::FunctionDeclaratorChunk;

  SourceLocation lparenLoc;
  ParameterDeclarationClauseAST* parameterDeclarationClause = nullptr;
  SourceLocation rparenLoc;
  List<SpecifierAST*>* cvQualifierList = nullptr;
  SourceLocation refLoc;
  ExceptionSpecifierAST* exceptionSpecifier = nullptr;
  List<AttributeSpecifierAST*>* attributeList = nullptr;
  TrailingReturnTypeAST* trailingReturnType = nullptr;
  TokenKind refOp = TokenKind::T_EOF_SYMBOL;
  bool isFinal = false;
  bool isOverride = false;
  bool isPure = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> FunctionDeclaratorChunkAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> FunctionDeclaratorChunkAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation lparenLoc,
      ParameterDeclarationClauseAST* parameterDeclarationClause,
      SourceLocation rparenLoc, List<SpecifierAST*>* cvQualifierList,
      SourceLocation refLoc, ExceptionSpecifierAST* exceptionSpecifier,
      List<AttributeSpecifierAST*>* attributeList,
      TrailingReturnTypeAST* trailingReturnType, TokenKind refOp, bool isFinal,
      bool isOverride, bool isPure) -> FunctionDeclaratorChunkAST*;

  [[nodiscard]] static auto create(
      Arena* arena, ParameterDeclarationClauseAST* parameterDeclarationClause,
      List<SpecifierAST*>* cvQualifierList,
      ExceptionSpecifierAST* exceptionSpecifier,
      List<AttributeSpecifierAST*>* attributeList,
      TrailingReturnTypeAST* trailingReturnType, TokenKind refOp, bool isFinal,
      bool isOverride, bool isPure) -> FunctionDeclaratorChunkAST*;

 protected:
  FunctionDeclaratorChunkAST() : DeclaratorChunkAST(Kind) {}
};

class ArrayDeclaratorChunkAST final : public DeclaratorChunkAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ArrayDeclaratorChunk;

  SourceLocation lbracketLoc;
  List<SpecifierAST*>* typeQualifierList = nullptr;
  ExpressionAST* expression = nullptr;
  ScopeSymbol* evaluationScope = nullptr;
  SourceLocation rbracketLoc;
  List<AttributeSpecifierAST*>* attributeList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ArrayDeclaratorChunkAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ArrayDeclaratorChunkAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lbracketLoc,
                                   List<SpecifierAST*>* typeQualifierList,
                                   ExpressionAST* expression,
                                   ScopeSymbol* evaluationScope,
                                   SourceLocation rbracketLoc,
                                   List<AttributeSpecifierAST*>* attributeList)
      -> ArrayDeclaratorChunkAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<SpecifierAST*>* typeQualifierList,
                                   ExpressionAST* expression,
                                   ScopeSymbol* evaluationScope,
                                   List<AttributeSpecifierAST*>* attributeList)
      -> ArrayDeclaratorChunkAST*;

 protected:
  ArrayDeclaratorChunkAST() : DeclaratorChunkAST(Kind) {}
};

class NameIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NameId;

  SourceLocation identifierLoc;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NameIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NameIdAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation identifierLoc,
                                   const Identifier* identifier) -> NameIdAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier)
      -> NameIdAST*;

 protected:
  NameIdAST() : UnqualifiedIdAST(Kind) {}
};

class DestructorIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DestructorId;

  SourceLocation tildeLoc;
  UnqualifiedIdAST* id = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DestructorIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DestructorIdAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation tildeLoc,
                                   UnqualifiedIdAST* id) -> DestructorIdAST*;

  [[nodiscard]] static auto create(Arena* arena, UnqualifiedIdAST* id)
      -> DestructorIdAST*;

 protected:
  DestructorIdAST() : UnqualifiedIdAST(Kind) {}
};

class DecltypeIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DecltypeId;

  DecltypeSpecifierAST* decltypeSpecifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DecltypeIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DecltypeIdAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   DecltypeSpecifierAST* decltypeSpecifier)
      -> DecltypeIdAST*;

 protected:
  DecltypeIdAST() : UnqualifiedIdAST(Kind) {}
};

class PackIndexIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PackIndexId;

  SpecifierAST* typeSpecifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> PackIndexIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> PackIndexIdAST*;

  [[nodiscard]] static auto create(Arena* arena, SpecifierAST* typeSpecifier)
      -> PackIndexIdAST*;

 protected:
  PackIndexIdAST() : UnqualifiedIdAST(Kind) {}
};

class OperatorFunctionIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::OperatorFunctionId;

  SourceLocation operatorLoc;
  SourceLocation opLoc;
  SourceLocation openLoc;
  SourceLocation closeLoc;
  TokenKind op = TokenKind::T_EOF_SYMBOL;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> OperatorFunctionIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> OperatorFunctionIdAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation operatorLoc,
                                   SourceLocation opLoc, SourceLocation openLoc,
                                   SourceLocation closeLoc, TokenKind op)
      -> OperatorFunctionIdAST*;

  [[nodiscard]] static auto create(Arena* arena, TokenKind op)
      -> OperatorFunctionIdAST*;

 protected:
  OperatorFunctionIdAST() : UnqualifiedIdAST(Kind) {}
};

class LiteralOperatorIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::LiteralOperatorId;

  SourceLocation operatorLoc;
  SourceLocation literalLoc;
  SourceLocation identifierLoc;
  const Literal* literal = nullptr;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> LiteralOperatorIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> LiteralOperatorIdAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation operatorLoc,
                                   SourceLocation literalLoc,
                                   SourceLocation identifierLoc,
                                   const Literal* literal,
                                   const Identifier* identifier)
      -> LiteralOperatorIdAST*;

  [[nodiscard]] static auto create(Arena* arena, const Literal* literal,
                                   const Identifier* identifier)
      -> LiteralOperatorIdAST*;

 protected:
  LiteralOperatorIdAST() : UnqualifiedIdAST(Kind) {}
};

class ConversionFunctionIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ConversionFunctionId;

  SourceLocation operatorLoc;
  TypeIdAST* typeId = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ConversionFunctionIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ConversionFunctionIdAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation operatorLoc,
                                   TypeIdAST* typeId)
      -> ConversionFunctionIdAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId)
      -> ConversionFunctionIdAST*;

 protected:
  ConversionFunctionIdAST() : UnqualifiedIdAST(Kind) {}
};

class SimpleTemplateIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SimpleTemplateId;

  SourceLocation identifierLoc;
  SourceLocation lessLoc;
  List<TemplateArgumentAST*>* templateArgumentList = nullptr;
  SourceLocation greaterLoc;
  const Identifier* identifier = nullptr;
  Symbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SimpleTemplateIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SimpleTemplateIdAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation identifierLoc, SourceLocation lessLoc,
      List<TemplateArgumentAST*>* templateArgumentList,
      SourceLocation greaterLoc, const Identifier* identifier, Symbol* symbol)
      -> SimpleTemplateIdAST*;

  [[nodiscard]] static auto create(
      Arena* arena, List<TemplateArgumentAST*>* templateArgumentList,
      const Identifier* identifier, Symbol* symbol) -> SimpleTemplateIdAST*;

 protected:
  SimpleTemplateIdAST() : UnqualifiedIdAST(Kind) {}
};

class LiteralOperatorTemplateIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::LiteralOperatorTemplateId;

  LiteralOperatorIdAST* literalOperatorId = nullptr;
  SourceLocation lessLoc;
  List<TemplateArgumentAST*>* templateArgumentList = nullptr;
  SourceLocation greaterLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> LiteralOperatorTemplateIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> LiteralOperatorTemplateIdAST*;

  [[nodiscard]] static auto create(
      Arena* arena, LiteralOperatorIdAST* literalOperatorId,
      SourceLocation lessLoc, List<TemplateArgumentAST*>* templateArgumentList,
      SourceLocation greaterLoc) -> LiteralOperatorTemplateIdAST*;

  [[nodiscard]] static auto create(
      Arena* arena, LiteralOperatorIdAST* literalOperatorId,
      List<TemplateArgumentAST*>* templateArgumentList)
      -> LiteralOperatorTemplateIdAST*;

 protected:
  LiteralOperatorTemplateIdAST() : UnqualifiedIdAST(Kind) {}
};

class OperatorFunctionTemplateIdAST final : public UnqualifiedIdAST {
 public:
  static constexpr ASTKind Kind = ASTKind::OperatorFunctionTemplateId;

  OperatorFunctionIdAST* operatorFunctionId = nullptr;
  SourceLocation lessLoc;
  List<TemplateArgumentAST*>* templateArgumentList = nullptr;
  SourceLocation greaterLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> OperatorFunctionTemplateIdAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> OperatorFunctionTemplateIdAST*;

  [[nodiscard]] static auto create(
      Arena* arena, OperatorFunctionIdAST* operatorFunctionId,
      SourceLocation lessLoc, List<TemplateArgumentAST*>* templateArgumentList,
      SourceLocation greaterLoc) -> OperatorFunctionTemplateIdAST*;

  [[nodiscard]] static auto create(
      Arena* arena, OperatorFunctionIdAST* operatorFunctionId,
      List<TemplateArgumentAST*>* templateArgumentList)
      -> OperatorFunctionTemplateIdAST*;

 protected:
  OperatorFunctionTemplateIdAST() : UnqualifiedIdAST(Kind) {}
};

class GlobalNestedNameSpecifierAST final : public NestedNameSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::GlobalNestedNameSpecifier;

  SourceLocation scopeLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> GlobalNestedNameSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> GlobalNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation scopeLoc,
                                   Symbol* symbol)
      -> GlobalNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, Symbol* symbol)
      -> GlobalNestedNameSpecifierAST*;

 protected:
  GlobalNestedNameSpecifierAST() : NestedNameSpecifierAST(Kind) {}
};

class SimpleNestedNameSpecifierAST final : public NestedNameSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SimpleNestedNameSpecifier;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation identifierLoc;
  const Identifier* identifier = nullptr;
  SourceLocation scopeLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> SimpleNestedNameSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> SimpleNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SourceLocation identifierLoc,
                                   const Identifier* identifier,
                                   SourceLocation scopeLoc, Symbol* symbol)
      -> SimpleNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   const Identifier* identifier, Symbol* symbol)
      -> SimpleNestedNameSpecifierAST*;

 protected:
  SimpleNestedNameSpecifierAST() : NestedNameSpecifierAST(Kind) {}
};

class DecltypeNestedNameSpecifierAST final : public NestedNameSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DecltypeNestedNameSpecifier;

  DecltypeSpecifierAST* decltypeSpecifier = nullptr;
  SourceLocation scopeLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> DecltypeNestedNameSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> DecltypeNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   DecltypeSpecifierAST* decltypeSpecifier,
                                   SourceLocation scopeLoc, Symbol* symbol)
      -> DecltypeNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   DecltypeSpecifierAST* decltypeSpecifier,
                                   Symbol* symbol)
      -> DecltypeNestedNameSpecifierAST*;

 protected:
  DecltypeNestedNameSpecifierAST() : NestedNameSpecifierAST(Kind) {}
};

class PackIndexNestedNameSpecifierAST final : public NestedNameSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::PackIndexNestedNameSpecifier;

  SpecifierAST* typeSpecifier = nullptr;
  SourceLocation scopeLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> PackIndexNestedNameSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> PackIndexNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SpecifierAST* typeSpecifier,
                                   SourceLocation scopeLoc, Symbol* symbol)
      -> PackIndexNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SpecifierAST* typeSpecifier,
                                   Symbol* symbol)
      -> PackIndexNestedNameSpecifierAST*;

 protected:
  PackIndexNestedNameSpecifierAST() : NestedNameSpecifierAST(Kind) {}
};

class TemplateNestedNameSpecifierAST final : public NestedNameSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TemplateNestedNameSpecifier;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  SourceLocation templateLoc;
  SimpleTemplateIdAST* templateId = nullptr;
  SourceLocation scopeLoc;
  bool isTemplateIntroduced = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> TemplateNestedNameSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> TemplateNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SourceLocation templateLoc,
                                   SimpleTemplateIdAST* templateId,
                                   SourceLocation scopeLoc,
                                   bool isTemplateIntroduced, Symbol* symbol)
      -> TemplateNestedNameSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   SimpleTemplateIdAST* templateId,
                                   bool isTemplateIntroduced, Symbol* symbol)
      -> TemplateNestedNameSpecifierAST*;

 protected:
  TemplateNestedNameSpecifierAST() : NestedNameSpecifierAST(Kind) {}
};

class DefaultFunctionBodyAST final : public FunctionBodyAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DefaultFunctionBody;

  SourceLocation equalLoc;
  SourceLocation defaultLoc;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DefaultFunctionBodyAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DefaultFunctionBodyAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation equalLoc,
                                   SourceLocation defaultLoc,
                                   SourceLocation semicolonLoc)
      -> DefaultFunctionBodyAST*;

 protected:
  DefaultFunctionBodyAST() : FunctionBodyAST(Kind) {}
};

class CompoundStatementFunctionBodyAST final : public FunctionBodyAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CompoundStatementFunctionBody;

  SourceLocation colonLoc;
  List<MemInitializerAST*>* memInitializerList = nullptr;
  CompoundStatementAST* statement = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> CompoundStatementFunctionBodyAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> CompoundStatementFunctionBodyAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation colonLoc,
                                   List<MemInitializerAST*>* memInitializerList,
                                   CompoundStatementAST* statement)
      -> CompoundStatementFunctionBodyAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<MemInitializerAST*>* memInitializerList,
                                   CompoundStatementAST* statement)
      -> CompoundStatementFunctionBodyAST*;

 protected:
  CompoundStatementFunctionBodyAST() : FunctionBodyAST(Kind) {}
};

class TryStatementFunctionBodyAST final : public FunctionBodyAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TryStatementFunctionBody;

  SourceLocation tryLoc;
  SourceLocation colonLoc;
  List<MemInitializerAST*>* memInitializerList = nullptr;
  CompoundStatementAST* statement = nullptr;
  List<HandlerAST*>* handlerList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> TryStatementFunctionBodyAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> TryStatementFunctionBodyAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation tryLoc,
                                   SourceLocation colonLoc,
                                   List<MemInitializerAST*>* memInitializerList,
                                   CompoundStatementAST* statement,
                                   List<HandlerAST*>* handlerList)
      -> TryStatementFunctionBodyAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<MemInitializerAST*>* memInitializerList,
                                   CompoundStatementAST* statement,
                                   List<HandlerAST*>* handlerList)
      -> TryStatementFunctionBodyAST*;

 protected:
  TryStatementFunctionBodyAST() : FunctionBodyAST(Kind) {}
};

class DeleteFunctionBodyAST final : public FunctionBodyAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DeleteFunctionBody;

  SourceLocation equalLoc;
  SourceLocation deleteLoc;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DeleteFunctionBodyAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DeleteFunctionBodyAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation equalLoc,
                                   SourceLocation deleteLoc,
                                   SourceLocation semicolonLoc)
      -> DeleteFunctionBodyAST*;

 protected:
  DeleteFunctionBodyAST() : FunctionBodyAST(Kind) {}
};

class TypeTemplateArgumentAST final : public TemplateArgumentAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeTemplateArgument;

  TypeIdAST* typeId = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeTemplateArgumentAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeTemplateArgumentAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId)
      -> TypeTemplateArgumentAST*;

 protected:
  TypeTemplateArgumentAST() : TemplateArgumentAST(Kind) {}
};

class ExpressionTemplateArgumentAST final : public TemplateArgumentAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ExpressionTemplateArgument;

  ExpressionAST* expression = nullptr;
  ScopeSymbol* evaluationScope = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ExpressionTemplateArgumentAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> ExpressionTemplateArgumentAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   ScopeSymbol* evaluationScope)
      -> ExpressionTemplateArgumentAST*;

 protected:
  ExpressionTemplateArgumentAST() : TemplateArgumentAST(Kind) {}
};

class ThrowExceptionSpecifierAST final : public ExceptionSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ThrowExceptionSpecifier;

  SourceLocation throwLoc;
  SourceLocation lparenLoc;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> ThrowExceptionSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ThrowExceptionSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation throwLoc,
                                   SourceLocation lparenLoc,
                                   SourceLocation rparenLoc)
      -> ThrowExceptionSpecifierAST*;

 protected:
  ThrowExceptionSpecifierAST() : ExceptionSpecifierAST(Kind) {}
};

class NoexceptSpecifierAST final : public ExceptionSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NoexceptSpecifier;

  SourceLocation noexceptLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NoexceptSpecifierAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NoexceptSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation noexceptLoc,
                                   SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation rparenLoc)
      -> NoexceptSpecifierAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression)
      -> NoexceptSpecifierAST*;

 protected:
  NoexceptSpecifierAST() : ExceptionSpecifierAST(Kind) {}
};

class SimpleRequirementAST final : public RequirementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SimpleRequirement;

  ExpressionAST* expression = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SimpleRequirementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SimpleRequirementAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   SourceLocation semicolonLoc)
      -> SimpleRequirementAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression)
      -> SimpleRequirementAST*;

 protected:
  SimpleRequirementAST() : RequirementAST(Kind) {}
};

class CompoundRequirementAST final : public RequirementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CompoundRequirement;

  SourceLocation lbraceLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation rbraceLoc;
  SourceLocation noexceptLoc;
  SourceLocation minusGreaterLoc;
  TypeConstraintAST* typeConstraint = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> CompoundRequirementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> CompoundRequirementAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation lbraceLoc, ExpressionAST* expression,
      SourceLocation rbraceLoc, SourceLocation noexceptLoc,
      SourceLocation minusGreaterLoc, TypeConstraintAST* typeConstraint,
      SourceLocation semicolonLoc) -> CompoundRequirementAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   TypeConstraintAST* typeConstraint)
      -> CompoundRequirementAST*;

 protected:
  CompoundRequirementAST() : RequirementAST(Kind) {}
};

class TypeRequirementAST final : public RequirementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeRequirement;

  SourceLocation typenameLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> TypeRequirementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> TypeRequirementAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation typenameLoc,
                                   TypeIdAST* typeId,
                                   SourceLocation semicolonLoc)
      -> TypeRequirementAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId)
      -> TypeRequirementAST*;

 protected:
  TypeRequirementAST() : RequirementAST(Kind) {}
};

class NestedRequirementAST final : public RequirementAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NestedRequirement;

  SourceLocation requiresLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation semicolonLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NestedRequirementAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NestedRequirementAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation requiresLoc,
                                   ExpressionAST* expression,
                                   SourceLocation semicolonLoc)
      -> NestedRequirementAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression)
      -> NestedRequirementAST*;

 protected:
  NestedRequirementAST() : RequirementAST(Kind) {}
};

class NewParenInitializerAST final : public NewInitializerAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NewParenInitializer;

  SourceLocation lparenLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation rparenLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NewParenInitializerAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NewParenInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation lparenLoc,
                                   List<ExpressionAST*>* expressionList,
                                   SourceLocation rparenLoc)
      -> NewParenInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<ExpressionAST*>* expressionList)
      -> NewParenInitializerAST*;

 protected:
  NewParenInitializerAST() : NewInitializerAST(Kind) {}
};

class NewBracedInitializerAST final : public NewInitializerAST {
 public:
  static constexpr ASTKind Kind = ASTKind::NewBracedInitializer;

  BracedInitListAST* bracedInitList = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> NewBracedInitializerAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> NewBracedInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   BracedInitListAST* bracedInitList)
      -> NewBracedInitializerAST*;

 protected:
  NewBracedInitializerAST() : NewInitializerAST(Kind) {}
};

class ParenMemInitializerAST final : public MemInitializerAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ParenMemInitializer;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  SourceLocation lparenLoc;
  List<ExpressionAST*>* expressionList = nullptr;
  SourceLocation rparenLoc;
  SourceLocation ellipsisLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ParenMemInitializerAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ParenMemInitializerAST*;

  [[nodiscard]] static auto create(
      Arena* arena, NestedNameSpecifierAST* nestedNameSpecifier,
      UnqualifiedIdAST* unqualifiedId, SourceLocation lparenLoc,
      List<ExpressionAST*>* expressionList, SourceLocation rparenLoc,
      SourceLocation ellipsisLoc, Symbol* symbol, FunctionSymbol* constructor,
      ObjectInitializationInfo initialization) -> ParenMemInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   List<ExpressionAST*>* expressionList,
                                   Symbol* symbol, FunctionSymbol* constructor,
                                   ObjectInitializationInfo initialization)
      -> ParenMemInitializerAST*;

 protected:
  ParenMemInitializerAST() : MemInitializerAST(Kind) {}
};

class BracedMemInitializerAST final : public MemInitializerAST {
 public:
  static constexpr ASTKind Kind = ASTKind::BracedMemInitializer;

  NestedNameSpecifierAST* nestedNameSpecifier = nullptr;
  UnqualifiedIdAST* unqualifiedId = nullptr;
  BracedInitListAST* bracedInitList = nullptr;
  SourceLocation ellipsisLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> BracedMemInitializerAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> BracedMemInitializerAST*;

  [[nodiscard]] static auto create(
      Arena* arena, NestedNameSpecifierAST* nestedNameSpecifier,
      UnqualifiedIdAST* unqualifiedId, BracedInitListAST* bracedInitList,
      SourceLocation ellipsisLoc, Symbol* symbol, FunctionSymbol* constructor,
      ObjectInitializationInfo initialization) -> BracedMemInitializerAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   NestedNameSpecifierAST* nestedNameSpecifier,
                                   UnqualifiedIdAST* unqualifiedId,
                                   BracedInitListAST* bracedInitList,
                                   Symbol* symbol, FunctionSymbol* constructor,
                                   ObjectInitializationInfo initialization)
      -> BracedMemInitializerAST*;

 protected:
  BracedMemInitializerAST() : MemInitializerAST(Kind) {}
};

class ThisLambdaCaptureAST final : public LambdaCaptureAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ThisLambdaCapture;

  SourceLocation thisLoc;
  ExpressionAST* initializer = nullptr;
  FieldSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ThisLambdaCaptureAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ThisLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation thisLoc,
                                   ExpressionAST* initializer,
                                   FieldSymbol* symbol)
      -> ThisLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* initializer,
                                   FieldSymbol* symbol)
      -> ThisLambdaCaptureAST*;

 protected:
  ThisLambdaCaptureAST() : LambdaCaptureAST(Kind) {}
};

class DerefThisLambdaCaptureAST final : public LambdaCaptureAST {
 public:
  static constexpr ASTKind Kind = ASTKind::DerefThisLambdaCapture;

  SourceLocation starLoc;
  SourceLocation thisLoc;
  ExpressionAST* initializer = nullptr;
  FieldSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> DerefThisLambdaCaptureAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> DerefThisLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation starLoc,
                                   SourceLocation thisLoc,
                                   ExpressionAST* initializer,
                                   FieldSymbol* symbol)
      -> DerefThisLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* initializer,
                                   FieldSymbol* symbol)
      -> DerefThisLambdaCaptureAST*;

 protected:
  DerefThisLambdaCaptureAST() : LambdaCaptureAST(Kind) {}
};

class SimpleLambdaCaptureAST final : public LambdaCaptureAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SimpleLambdaCapture;

  SourceLocation identifierLoc;
  SourceLocation ellipsisLoc;
  const Identifier* identifier = nullptr;
  ExpressionAST* initializer = nullptr;
  FieldSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SimpleLambdaCaptureAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SimpleLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation identifierLoc,
                                   SourceLocation ellipsisLoc,
                                   const Identifier* identifier,
                                   ExpressionAST* initializer,
                                   FieldSymbol* symbol)
      -> SimpleLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier,
                                   ExpressionAST* initializer,
                                   FieldSymbol* symbol)
      -> SimpleLambdaCaptureAST*;

 protected:
  SimpleLambdaCaptureAST() : LambdaCaptureAST(Kind) {}
};

class RefLambdaCaptureAST final : public LambdaCaptureAST {
 public:
  static constexpr ASTKind Kind = ASTKind::RefLambdaCapture;

  SourceLocation ampLoc;
  SourceLocation identifierLoc;
  SourceLocation ellipsisLoc;
  const Identifier* identifier = nullptr;
  ExpressionAST* initializer = nullptr;
  FieldSymbol* symbol = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> RefLambdaCaptureAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> RefLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation ampLoc,
                                   SourceLocation identifierLoc,
                                   SourceLocation ellipsisLoc,
                                   const Identifier* identifier,
                                   ExpressionAST* initializer,
                                   FieldSymbol* symbol) -> RefLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier,
                                   ExpressionAST* initializer,
                                   FieldSymbol* symbol) -> RefLambdaCaptureAST*;

 protected:
  RefLambdaCaptureAST() : LambdaCaptureAST(Kind) {}
};

class RefInitLambdaCaptureAST final : public LambdaCaptureAST {
 public:
  static constexpr ASTKind Kind = ASTKind::RefInitLambdaCapture;

  SourceLocation ampLoc;
  SourceLocation ellipsisLoc;
  SourceLocation identifierLoc;
  ExpressionAST* initializer = nullptr;
  const Identifier* identifier = nullptr;
  FieldSymbol* symbol = nullptr;
  VariableSymbol* variable = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> RefInitLambdaCaptureAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> RefInitLambdaCaptureAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation ampLoc, SourceLocation ellipsisLoc,
      SourceLocation identifierLoc, ExpressionAST* initializer,
      const Identifier* identifier, FieldSymbol* symbol,
      VariableSymbol* variable) -> RefInitLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* initializer,
                                   const Identifier* identifier,
                                   FieldSymbol* symbol,
                                   VariableSymbol* variable)
      -> RefInitLambdaCaptureAST*;

 protected:
  RefInitLambdaCaptureAST() : LambdaCaptureAST(Kind) {}
};

class InitLambdaCaptureAST final : public LambdaCaptureAST {
 public:
  static constexpr ASTKind Kind = ASTKind::InitLambdaCapture;

  SourceLocation ellipsisLoc;
  SourceLocation identifierLoc;
  ExpressionAST* initializer = nullptr;
  const Identifier* identifier = nullptr;
  FieldSymbol* symbol = nullptr;
  VariableSymbol* variable = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> InitLambdaCaptureAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> InitLambdaCaptureAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation ellipsisLoc, SourceLocation identifierLoc,
      ExpressionAST* initializer, const Identifier* identifier,
      FieldSymbol* symbol, VariableSymbol* variable) -> InitLambdaCaptureAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* initializer,
                                   const Identifier* identifier,
                                   FieldSymbol* symbol,
                                   VariableSymbol* variable)
      -> InitLambdaCaptureAST*;

 protected:
  InitLambdaCaptureAST() : LambdaCaptureAST(Kind) {}
};

class EllipsisExceptionDeclarationAST final : public ExceptionDeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::EllipsisExceptionDeclaration;

  SourceLocation ellipsisLoc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> EllipsisExceptionDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> EllipsisExceptionDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation ellipsisLoc)
      -> EllipsisExceptionDeclarationAST*;

 protected:
  EllipsisExceptionDeclarationAST() : ExceptionDeclarationAST(Kind) {}
};

class TypeExceptionDeclarationAST final : public ExceptionDeclarationAST {
 public:
  static constexpr ASTKind Kind = ASTKind::TypeExceptionDeclaration;

  List<AttributeSpecifierAST*>* attributeList = nullptr;
  List<SpecifierAST*>* typeSpecifierList = nullptr;
  DeclaratorAST* declarator = nullptr;
  VariableSymbol* symbol = nullptr;
  VariableSymbol* exceptionObject = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena)
      -> TypeExceptionDeclarationAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena)
      -> TypeExceptionDeclarationAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeSpecifierAST*>* attributeList,
                                   List<SpecifierAST*>* typeSpecifierList,
                                   DeclaratorAST* declarator,
                                   VariableSymbol* symbol,
                                   VariableSymbol* exceptionObject)
      -> TypeExceptionDeclarationAST*;

 protected:
  TypeExceptionDeclarationAST() : ExceptionDeclarationAST(Kind) {}
};

class CxxAttributeAST final : public AttributeSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::CxxAttribute;

  SourceLocation lbracketLoc;
  SourceLocation lbracket2Loc;
  AttributeUsingPrefixAST* attributeUsingPrefix = nullptr;
  List<AttributeAST*>* attributeList = nullptr;
  SourceLocation rbracketLoc;
  SourceLocation rbracket2Loc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> CxxAttributeAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> CxxAttributeAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation lbracketLoc, SourceLocation lbracket2Loc,
      AttributeUsingPrefixAST* attributeUsingPrefix,
      List<AttributeAST*>* attributeList, SourceLocation rbracketLoc,
      SourceLocation rbracket2Loc, const AttributeMap* attributes)
      -> CxxAttributeAST*;

  [[nodiscard]] static auto create(
      Arena* arena, AttributeUsingPrefixAST* attributeUsingPrefix,
      List<AttributeAST*>* attributeList, const AttributeMap* attributes)
      -> CxxAttributeAST*;

 protected:
  CxxAttributeAST() : AttributeSpecifierAST(Kind) {}
};

class GccAttributeAST final : public AttributeSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::GccAttribute;

  SourceLocation attributeLoc;
  SourceLocation lparenLoc;
  SourceLocation lparen2Loc;
  List<AttributeAST*>* attributeList = nullptr;
  SourceLocation rparenLoc;
  SourceLocation rparen2Loc;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> GccAttributeAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> GccAttributeAST*;

  [[nodiscard]] static auto create(
      Arena* arena, SourceLocation attributeLoc, SourceLocation lparenLoc,
      SourceLocation lparen2Loc, List<AttributeAST*>* attributeList,
      SourceLocation rparenLoc, SourceLocation rparen2Loc,
      const AttributeMap* attributes) -> GccAttributeAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   List<AttributeAST*>* attributeList,
                                   const AttributeMap* attributes)
      -> GccAttributeAST*;

 protected:
  GccAttributeAST() : AttributeSpecifierAST(Kind) {}
};

class AlignasAttributeAST final : public AttributeSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AlignasAttribute;

  SourceLocation alignasLoc;
  SourceLocation lparenLoc;
  ExpressionAST* expression = nullptr;
  SourceLocation ellipsisLoc;
  SourceLocation rparenLoc;
  bool isPack = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AlignasAttributeAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AlignasAttributeAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation alignasLoc,
                                   SourceLocation lparenLoc,
                                   ExpressionAST* expression,
                                   SourceLocation ellipsisLoc,
                                   SourceLocation rparenLoc, bool isPack,
                                   const AttributeMap* attributes)
      -> AlignasAttributeAST*;

  [[nodiscard]] static auto create(Arena* arena, ExpressionAST* expression,
                                   bool isPack, const AttributeMap* attributes)
      -> AlignasAttributeAST*;

 protected:
  AlignasAttributeAST() : AttributeSpecifierAST(Kind) {}
};

class AlignasTypeAttributeAST final : public AttributeSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AlignasTypeAttribute;

  SourceLocation alignasLoc;
  SourceLocation lparenLoc;
  TypeIdAST* typeId = nullptr;
  SourceLocation ellipsisLoc;
  SourceLocation rparenLoc;
  bool isPack = false;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AlignasTypeAttributeAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AlignasTypeAttributeAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation alignasLoc,
                                   SourceLocation lparenLoc, TypeIdAST* typeId,
                                   SourceLocation ellipsisLoc,
                                   SourceLocation rparenLoc, bool isPack,
                                   const AttributeMap* attributes)
      -> AlignasTypeAttributeAST*;

  [[nodiscard]] static auto create(Arena* arena, TypeIdAST* typeId, bool isPack,
                                   const AttributeMap* attributes)
      -> AlignasTypeAttributeAST*;

 protected:
  AlignasTypeAttributeAST() : AttributeSpecifierAST(Kind) {}
};

class AsmAttributeAST final : public AttributeSpecifierAST {
 public:
  static constexpr ASTKind Kind = ASTKind::AsmAttribute;

  SourceLocation asmLoc;
  SourceLocation lparenLoc;
  SourceLocation literalLoc;
  SourceLocation rparenLoc;
  const Literal* literal = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> AsmAttributeAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> AsmAttributeAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation asmLoc,
                                   SourceLocation lparenLoc,
                                   SourceLocation literalLoc,
                                   SourceLocation rparenLoc,
                                   const Literal* literal,
                                   const AttributeMap* attributes)
      -> AsmAttributeAST*;

  [[nodiscard]] static auto create(Arena* arena, const Literal* literal,
                                   const AttributeMap* attributes)
      -> AsmAttributeAST*;

 protected:
  AsmAttributeAST() : AttributeSpecifierAST(Kind) {}
};

class ScopedAttributeTokenAST final : public AttributeTokenAST {
 public:
  static constexpr ASTKind Kind = ASTKind::ScopedAttributeToken;

  SourceLocation attributeNamespaceLoc;
  SourceLocation scopeLoc;
  SourceLocation identifierLoc;
  const Identifier* attributeNamespace = nullptr;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> ScopedAttributeTokenAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> ScopedAttributeTokenAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   SourceLocation attributeNamespaceLoc,
                                   SourceLocation scopeLoc,
                                   SourceLocation identifierLoc,
                                   const Identifier* attributeNamespace,
                                   const Identifier* identifier)
      -> ScopedAttributeTokenAST*;

  [[nodiscard]] static auto create(Arena* arena,
                                   const Identifier* attributeNamespace,
                                   const Identifier* identifier)
      -> ScopedAttributeTokenAST*;

 protected:
  ScopedAttributeTokenAST() : AttributeTokenAST(Kind) {}
};

class SimpleAttributeTokenAST final : public AttributeTokenAST {
 public:
  static constexpr ASTKind Kind = ASTKind::SimpleAttributeToken;

  SourceLocation identifierLoc;
  const Identifier* identifier = nullptr;

  void accept(ASTVisitor* visitor) override { visitor->visit(this); }

  [[nodiscard]] auto clone(Arena* arena) -> SimpleAttributeTokenAST* override;

  [[nodiscard]] auto firstSourceLocation() -> SourceLocation override;
  [[nodiscard]] auto lastSourceLocation() -> SourceLocation override;

  [[nodiscard]] static auto create(Arena* arena) -> SimpleAttributeTokenAST*;

  [[nodiscard]] static auto create(Arena* arena, SourceLocation identifierLoc,
                                   const Identifier* identifier)
      -> SimpleAttributeTokenAST*;

  [[nodiscard]] static auto create(Arena* arena, const Identifier* identifier)
      -> SimpleAttributeTokenAST*;

 protected:
  SimpleAttributeTokenAST() : AttributeTokenAST(Kind) {}
};

template <typename T>
[[nodiscard]] auto ast_cast(AST* ast) -> T* {
  return ast && ast->kind() == T::Kind ? static_cast<T*>(ast) : nullptr;
}

template <typename Visitor>
auto visit(Visitor&& visitor, UnitAST* ast) {
  switch (ast->kind()) {
    case TranslationUnitAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TranslationUnitAST*>(ast));
    case ModuleUnitAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ModuleUnitAST*>(ast));
    default:
      cxx_runtime_error("unexpected Unit");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<UnitAST>(AST* ast) -> UnitAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case TranslationUnitAST::Kind:
    case ModuleUnitAST::Kind:
      return static_cast<UnitAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, DeclarationAST* ast) {
  switch (ast->kind()) {
    case SimpleDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SimpleDeclarationAST*>(ast));
    case AsmDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AsmDeclarationAST*>(ast));
    case NamespaceAliasDefinitionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NamespaceAliasDefinitionAST*>(ast));
    case UsingDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<UsingDeclarationAST*>(ast));
    case UsingEnumDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<UsingEnumDeclarationAST*>(ast));
    case UsingDirectiveAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<UsingDirectiveAST*>(ast));
    case StaticAssertDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<StaticAssertDeclarationAST*>(ast));
    case ConstevalBlockDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConstevalBlockDeclarationAST*>(ast));
    case AliasDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AliasDeclarationAST*>(ast));
    case OpaqueEnumDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<OpaqueEnumDeclarationAST*>(ast));
    case FunctionDefinitionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<FunctionDefinitionAST*>(ast));
    case TemplateDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TemplateDeclarationAST*>(ast));
    case ConceptDefinitionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConceptDefinitionAST*>(ast));
    case DeductionGuideAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DeductionGuideAST*>(ast));
    case ExplicitInstantiationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ExplicitInstantiationAST*>(ast));
    case ExportDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ExportDeclarationAST*>(ast));
    case ExportCompoundDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ExportCompoundDeclarationAST*>(ast));
    case LinkageSpecificationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<LinkageSpecificationAST*>(ast));
    case NamespaceDefinitionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NamespaceDefinitionAST*>(ast));
    case EmptyDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<EmptyDeclarationAST*>(ast));
    case AttributeDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AttributeDeclarationAST*>(ast));
    case ModuleImportDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ModuleImportDeclarationAST*>(ast));
    case ParameterDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ParameterDeclarationAST*>(ast));
    case AccessDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AccessDeclarationAST*>(ast));
    case ForRangeDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ForRangeDeclarationAST*>(ast));
    case StructuredBindingDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<StructuredBindingDeclarationAST*>(ast));
    default:
      cxx_runtime_error("unexpected Declaration");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<DeclarationAST>(AST* ast)
    -> DeclarationAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case SimpleDeclarationAST::Kind:
    case AsmDeclarationAST::Kind:
    case NamespaceAliasDefinitionAST::Kind:
    case UsingDeclarationAST::Kind:
    case UsingEnumDeclarationAST::Kind:
    case UsingDirectiveAST::Kind:
    case StaticAssertDeclarationAST::Kind:
    case ConstevalBlockDeclarationAST::Kind:
    case AliasDeclarationAST::Kind:
    case OpaqueEnumDeclarationAST::Kind:
    case FunctionDefinitionAST::Kind:
    case TemplateDeclarationAST::Kind:
    case ConceptDefinitionAST::Kind:
    case DeductionGuideAST::Kind:
    case ExplicitInstantiationAST::Kind:
    case ExportDeclarationAST::Kind:
    case ExportCompoundDeclarationAST::Kind:
    case LinkageSpecificationAST::Kind:
    case NamespaceDefinitionAST::Kind:
    case EmptyDeclarationAST::Kind:
    case AttributeDeclarationAST::Kind:
    case ModuleImportDeclarationAST::Kind:
    case ParameterDeclarationAST::Kind:
    case AccessDeclarationAST::Kind:
    case ForRangeDeclarationAST::Kind:
    case StructuredBindingDeclarationAST::Kind:
      return static_cast<DeclarationAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, StatementAST* ast) {
  switch (ast->kind()) {
    case LabeledStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<LabeledStatementAST*>(ast));
    case CaseStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CaseStatementAST*>(ast));
    case DefaultStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DefaultStatementAST*>(ast));
    case ExpressionStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ExpressionStatementAST*>(ast));
    case CompoundStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CompoundStatementAST*>(ast));
    case IfStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<IfStatementAST*>(ast));
    case ConstevalIfStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConstevalIfStatementAST*>(ast));
    case SwitchStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SwitchStatementAST*>(ast));
    case WhileStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<WhileStatementAST*>(ast));
    case DoStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DoStatementAST*>(ast));
    case ForRangeStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ForRangeStatementAST*>(ast));
    case ForStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ForStatementAST*>(ast));
    case BreakStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BreakStatementAST*>(ast));
    case ContinueStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ContinueStatementAST*>(ast));
    case ReturnStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ReturnStatementAST*>(ast));
    case CoroutineReturnStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CoroutineReturnStatementAST*>(ast));
    case GotoStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<GotoStatementAST*>(ast));
    case DeclarationStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DeclarationStatementAST*>(ast));
    case TryBlockStatementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TryBlockStatementAST*>(ast));
    default:
      cxx_runtime_error("unexpected Statement");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<StatementAST>(AST* ast) -> StatementAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case LabeledStatementAST::Kind:
    case CaseStatementAST::Kind:
    case DefaultStatementAST::Kind:
    case ExpressionStatementAST::Kind:
    case CompoundStatementAST::Kind:
    case IfStatementAST::Kind:
    case ConstevalIfStatementAST::Kind:
    case SwitchStatementAST::Kind:
    case WhileStatementAST::Kind:
    case DoStatementAST::Kind:
    case ForRangeStatementAST::Kind:
    case ForStatementAST::Kind:
    case BreakStatementAST::Kind:
    case ContinueStatementAST::Kind:
    case ReturnStatementAST::Kind:
    case CoroutineReturnStatementAST::Kind:
    case GotoStatementAST::Kind:
    case DeclarationStatementAST::Kind:
    case TryBlockStatementAST::Kind:
      return static_cast<StatementAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, ExpressionAST* ast) {
  switch (ast->kind()) {
    case CharLiteralExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CharLiteralExpressionAST*>(ast));
    case BoolLiteralExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BoolLiteralExpressionAST*>(ast));
    case IntLiteralExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<IntLiteralExpressionAST*>(ast));
    case FloatLiteralExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<FloatLiteralExpressionAST*>(ast));
    case NullptrLiteralExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NullptrLiteralExpressionAST*>(ast));
    case StringLiteralExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<StringLiteralExpressionAST*>(ast));
    case UserDefinedStringLiteralExpressionAST::Kind:
      return std::invoke(
          std::forward<Visitor>(visitor),
          static_cast<UserDefinedStringLiteralExpressionAST*>(ast));
    case ObjectLiteralExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ObjectLiteralExpressionAST*>(ast));
    case ThisExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ThisExpressionAST*>(ast));
    case PackIndexExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PackIndexExpressionAST*>(ast));
    case GenericSelectionExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<GenericSelectionExpressionAST*>(ast));
    case NestedStatementExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NestedStatementExpressionAST*>(ast));
    case DefaultInitializerExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DefaultInitializerExpressionAST*>(ast));
    case NestedExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NestedExpressionAST*>(ast));
    case IdExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<IdExpressionAST*>(ast));
    case LambdaExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<LambdaExpressionAST*>(ast));
    case BlockLiteralExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BlockLiteralExpressionAST*>(ast));
    case FoldExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<FoldExpressionAST*>(ast));
    case RightFoldExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<RightFoldExpressionAST*>(ast));
    case LeftFoldExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<LeftFoldExpressionAST*>(ast));
    case RequiresExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<RequiresExpressionAST*>(ast));
    case VaArgExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<VaArgExpressionAST*>(ast));
    case SubscriptExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SubscriptExpressionAST*>(ast));
    case CallExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CallExpressionAST*>(ast));
    case TypeConstructionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeConstructionAST*>(ast));
    case BracedTypeConstructionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BracedTypeConstructionAST*>(ast));
    case SpliceMemberExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SpliceMemberExpressionAST*>(ast));
    case MemberExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<MemberExpressionAST*>(ast));
    case PostIncrExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PostIncrExpressionAST*>(ast));
    case CppCastExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CppCastExpressionAST*>(ast));
    case BuiltinBitCastExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BuiltinBitCastExpressionAST*>(ast));
    case BuiltinConvertVectorExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BuiltinConvertVectorExpressionAST*>(ast));
    case BuiltinOffsetofExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BuiltinOffsetofExpressionAST*>(ast));
    case TypeidExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeidExpressionAST*>(ast));
    case TypeidOfTypeExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeidOfTypeExpressionAST*>(ast));
    case SpliceExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SpliceExpressionAST*>(ast));
    case GlobalScopeReflectExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<GlobalScopeReflectExpressionAST*>(ast));
    case NamespaceReflectExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NamespaceReflectExpressionAST*>(ast));
    case TypeIdReflectExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeIdReflectExpressionAST*>(ast));
    case ReflectExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ReflectExpressionAST*>(ast));
    case LabelAddressExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<LabelAddressExpressionAST*>(ast));
    case UnaryExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<UnaryExpressionAST*>(ast));
    case AwaitExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AwaitExpressionAST*>(ast));
    case SizeofExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SizeofExpressionAST*>(ast));
    case SizeofTypeExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SizeofTypeExpressionAST*>(ast));
    case SizeofPackExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SizeofPackExpressionAST*>(ast));
    case AlignofTypeExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AlignofTypeExpressionAST*>(ast));
    case AlignofExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AlignofExpressionAST*>(ast));
    case NoexceptExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NoexceptExpressionAST*>(ast));
    case NewExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NewExpressionAST*>(ast));
    case DeleteExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DeleteExpressionAST*>(ast));
    case CastExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CastExpressionAST*>(ast));
    case ImplicitCastExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ImplicitCastExpressionAST*>(ast));
    case ConstExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConstExpressionAST*>(ast));
    case BinaryExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BinaryExpressionAST*>(ast));
    case ConditionalExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConditionalExpressionAST*>(ast));
    case YieldExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<YieldExpressionAST*>(ast));
    case ThrowExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ThrowExpressionAST*>(ast));
    case AssignmentExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AssignmentExpressionAST*>(ast));
    case TargetExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TargetExpressionAST*>(ast));
    case RightExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<RightExpressionAST*>(ast));
    case CompoundAssignmentExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CompoundAssignmentExpressionAST*>(ast));
    case PackExpansionExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PackExpansionExpressionAST*>(ast));
    case DesignatedInitializerClauseAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DesignatedInitializerClauseAST*>(ast));
    case TypeTraitExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeTraitExpressionAST*>(ast));
    case ConditionExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConditionExpressionAST*>(ast));
    case EqualInitializerAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<EqualInitializerAST*>(ast));
    case BracedInitListAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BracedInitListAST*>(ast));
    case ParenInitializerAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ParenInitializerAST*>(ast));
    case ThreeWayComparisonExpressionAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ThreeWayComparisonExpressionAST*>(ast));
    default:
      cxx_runtime_error("unexpected Expression");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<ExpressionAST>(AST* ast) -> ExpressionAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case CharLiteralExpressionAST::Kind:
    case BoolLiteralExpressionAST::Kind:
    case IntLiteralExpressionAST::Kind:
    case FloatLiteralExpressionAST::Kind:
    case NullptrLiteralExpressionAST::Kind:
    case StringLiteralExpressionAST::Kind:
    case UserDefinedStringLiteralExpressionAST::Kind:
    case ObjectLiteralExpressionAST::Kind:
    case ThisExpressionAST::Kind:
    case PackIndexExpressionAST::Kind:
    case GenericSelectionExpressionAST::Kind:
    case NestedStatementExpressionAST::Kind:
    case DefaultInitializerExpressionAST::Kind:
    case NestedExpressionAST::Kind:
    case IdExpressionAST::Kind:
    case LambdaExpressionAST::Kind:
    case BlockLiteralExpressionAST::Kind:
    case FoldExpressionAST::Kind:
    case RightFoldExpressionAST::Kind:
    case LeftFoldExpressionAST::Kind:
    case RequiresExpressionAST::Kind:
    case VaArgExpressionAST::Kind:
    case SubscriptExpressionAST::Kind:
    case CallExpressionAST::Kind:
    case TypeConstructionAST::Kind:
    case BracedTypeConstructionAST::Kind:
    case SpliceMemberExpressionAST::Kind:
    case MemberExpressionAST::Kind:
    case PostIncrExpressionAST::Kind:
    case CppCastExpressionAST::Kind:
    case BuiltinBitCastExpressionAST::Kind:
    case BuiltinConvertVectorExpressionAST::Kind:
    case BuiltinOffsetofExpressionAST::Kind:
    case TypeidExpressionAST::Kind:
    case TypeidOfTypeExpressionAST::Kind:
    case SpliceExpressionAST::Kind:
    case GlobalScopeReflectExpressionAST::Kind:
    case NamespaceReflectExpressionAST::Kind:
    case TypeIdReflectExpressionAST::Kind:
    case ReflectExpressionAST::Kind:
    case LabelAddressExpressionAST::Kind:
    case UnaryExpressionAST::Kind:
    case AwaitExpressionAST::Kind:
    case SizeofExpressionAST::Kind:
    case SizeofTypeExpressionAST::Kind:
    case SizeofPackExpressionAST::Kind:
    case AlignofTypeExpressionAST::Kind:
    case AlignofExpressionAST::Kind:
    case NoexceptExpressionAST::Kind:
    case NewExpressionAST::Kind:
    case DeleteExpressionAST::Kind:
    case CastExpressionAST::Kind:
    case ImplicitCastExpressionAST::Kind:
    case ConstExpressionAST::Kind:
    case BinaryExpressionAST::Kind:
    case ConditionalExpressionAST::Kind:
    case YieldExpressionAST::Kind:
    case ThrowExpressionAST::Kind:
    case AssignmentExpressionAST::Kind:
    case TargetExpressionAST::Kind:
    case RightExpressionAST::Kind:
    case CompoundAssignmentExpressionAST::Kind:
    case PackExpansionExpressionAST::Kind:
    case DesignatedInitializerClauseAST::Kind:
    case TypeTraitExpressionAST::Kind:
    case ConditionExpressionAST::Kind:
    case EqualInitializerAST::Kind:
    case BracedInitListAST::Kind:
    case ParenInitializerAST::Kind:
    case ThreeWayComparisonExpressionAST::Kind:
      return static_cast<ExpressionAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, GenericAssociationAST* ast) {
  switch (ast->kind()) {
    case DefaultGenericAssociationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DefaultGenericAssociationAST*>(ast));
    case TypeGenericAssociationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeGenericAssociationAST*>(ast));
    default:
      cxx_runtime_error("unexpected GenericAssociation");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<GenericAssociationAST>(AST* ast)
    -> GenericAssociationAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case DefaultGenericAssociationAST::Kind:
    case TypeGenericAssociationAST::Kind:
      return static_cast<GenericAssociationAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, DesignatorAST* ast) {
  switch (ast->kind()) {
    case DotDesignatorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DotDesignatorAST*>(ast));
    case SubscriptDesignatorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SubscriptDesignatorAST*>(ast));
    default:
      cxx_runtime_error("unexpected Designator");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<DesignatorAST>(AST* ast) -> DesignatorAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case DotDesignatorAST::Kind:
    case SubscriptDesignatorAST::Kind:
      return static_cast<DesignatorAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, TemplateParameterAST* ast) {
  switch (ast->kind()) {
    case TemplateTypeParameterAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TemplateTypeParameterAST*>(ast));
    case NonTypeTemplateParameterAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NonTypeTemplateParameterAST*>(ast));
    case TypenameTypeParameterAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypenameTypeParameterAST*>(ast));
    case ConstraintTypeParameterAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConstraintTypeParameterAST*>(ast));
    default:
      cxx_runtime_error("unexpected TemplateParameter");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<TemplateParameterAST>(AST* ast)
    -> TemplateParameterAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case TemplateTypeParameterAST::Kind:
    case NonTypeTemplateParameterAST::Kind:
    case TypenameTypeParameterAST::Kind:
    case ConstraintTypeParameterAST::Kind:
      return static_cast<TemplateParameterAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, SpecifierAST* ast) {
  switch (ast->kind()) {
    case TypedefSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypedefSpecifierAST*>(ast));
    case FriendSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<FriendSpecifierAST*>(ast));
    case ConstevalSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConstevalSpecifierAST*>(ast));
    case ConstinitSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConstinitSpecifierAST*>(ast));
    case ConstexprSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConstexprSpecifierAST*>(ast));
    case InlineSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<InlineSpecifierAST*>(ast));
    case NoreturnSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NoreturnSpecifierAST*>(ast));
    case StaticSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<StaticSpecifierAST*>(ast));
    case ExternSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ExternSpecifierAST*>(ast));
    case RegisterSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<RegisterSpecifierAST*>(ast));
    case ThreadLocalSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ThreadLocalSpecifierAST*>(ast));
    case ThreadSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ThreadSpecifierAST*>(ast));
    case MutableSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<MutableSpecifierAST*>(ast));
    case VirtualSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<VirtualSpecifierAST*>(ast));
    case ExplicitSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ExplicitSpecifierAST*>(ast));
    case AutoTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AutoTypeSpecifierAST*>(ast));
    case VoidTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<VoidTypeSpecifierAST*>(ast));
    case SizeTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SizeTypeSpecifierAST*>(ast));
    case SignTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SignTypeSpecifierAST*>(ast));
    case BuiltinTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BuiltinTypeSpecifierAST*>(ast));
    case UnaryBuiltinTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<UnaryBuiltinTypeSpecifierAST*>(ast));
    case BinaryBuiltinTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BinaryBuiltinTypeSpecifierAST*>(ast));
    case IntegralTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<IntegralTypeSpecifierAST*>(ast));
    case FloatingPointTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<FloatingPointTypeSpecifierAST*>(ast));
    case ComplexTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ComplexTypeSpecifierAST*>(ast));
    case NamedTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NamedTypeSpecifierAST*>(ast));
    case AtomicTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AtomicTypeSpecifierAST*>(ast));
    case BitIntTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BitIntTypeSpecifierAST*>(ast));
    case UnderlyingTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<UnderlyingTypeSpecifierAST*>(ast));
    case PackIndexTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PackIndexTypeSpecifierAST*>(ast));
    case ElaboratedTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ElaboratedTypeSpecifierAST*>(ast));
    case DecltypeAutoSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DecltypeAutoSpecifierAST*>(ast));
    case DecltypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DecltypeSpecifierAST*>(ast));
    case PlaceholderTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PlaceholderTypeSpecifierAST*>(ast));
    case ConstQualifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConstQualifierAST*>(ast));
    case VolatileQualifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<VolatileQualifierAST*>(ast));
    case AtomicQualifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AtomicQualifierAST*>(ast));
    case RestrictQualifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<RestrictQualifierAST*>(ast));
    case NullabilityQualifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NullabilityQualifierAST*>(ast));
    case OpaqueEnumSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<OpaqueEnumSpecifierAST*>(ast));
    case EnumSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<EnumSpecifierAST*>(ast));
    case ClassSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ClassSpecifierAST*>(ast));
    case TypenameSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypenameSpecifierAST*>(ast));
    case SplicerTypeSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SplicerTypeSpecifierAST*>(ast));
    default:
      cxx_runtime_error("unexpected Specifier");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<SpecifierAST>(AST* ast) -> SpecifierAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case TypedefSpecifierAST::Kind:
    case FriendSpecifierAST::Kind:
    case ConstevalSpecifierAST::Kind:
    case ConstinitSpecifierAST::Kind:
    case ConstexprSpecifierAST::Kind:
    case InlineSpecifierAST::Kind:
    case NoreturnSpecifierAST::Kind:
    case StaticSpecifierAST::Kind:
    case ExternSpecifierAST::Kind:
    case RegisterSpecifierAST::Kind:
    case ThreadLocalSpecifierAST::Kind:
    case ThreadSpecifierAST::Kind:
    case MutableSpecifierAST::Kind:
    case VirtualSpecifierAST::Kind:
    case ExplicitSpecifierAST::Kind:
    case AutoTypeSpecifierAST::Kind:
    case VoidTypeSpecifierAST::Kind:
    case SizeTypeSpecifierAST::Kind:
    case SignTypeSpecifierAST::Kind:
    case BuiltinTypeSpecifierAST::Kind:
    case UnaryBuiltinTypeSpecifierAST::Kind:
    case BinaryBuiltinTypeSpecifierAST::Kind:
    case IntegralTypeSpecifierAST::Kind:
    case FloatingPointTypeSpecifierAST::Kind:
    case ComplexTypeSpecifierAST::Kind:
    case NamedTypeSpecifierAST::Kind:
    case AtomicTypeSpecifierAST::Kind:
    case BitIntTypeSpecifierAST::Kind:
    case UnderlyingTypeSpecifierAST::Kind:
    case PackIndexTypeSpecifierAST::Kind:
    case ElaboratedTypeSpecifierAST::Kind:
    case DecltypeAutoSpecifierAST::Kind:
    case DecltypeSpecifierAST::Kind:
    case PlaceholderTypeSpecifierAST::Kind:
    case ConstQualifierAST::Kind:
    case VolatileQualifierAST::Kind:
    case AtomicQualifierAST::Kind:
    case RestrictQualifierAST::Kind:
    case NullabilityQualifierAST::Kind:
    case OpaqueEnumSpecifierAST::Kind:
    case EnumSpecifierAST::Kind:
    case ClassSpecifierAST::Kind:
    case TypenameSpecifierAST::Kind:
    case SplicerTypeSpecifierAST::Kind:
      return static_cast<SpecifierAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, PtrOperatorAST* ast) {
  switch (ast->kind()) {
    case PointerOperatorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PointerOperatorAST*>(ast));
    case ReferenceOperatorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ReferenceOperatorAST*>(ast));
    case PtrToMemberOperatorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PtrToMemberOperatorAST*>(ast));
    case BlockPointerOperatorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BlockPointerOperatorAST*>(ast));
    default:
      cxx_runtime_error("unexpected PtrOperator");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<PtrOperatorAST>(AST* ast)
    -> PtrOperatorAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case PointerOperatorAST::Kind:
    case ReferenceOperatorAST::Kind:
    case PtrToMemberOperatorAST::Kind:
    case BlockPointerOperatorAST::Kind:
      return static_cast<PtrOperatorAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, CoreDeclaratorAST* ast) {
  switch (ast->kind()) {
    case BitfieldDeclaratorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BitfieldDeclaratorAST*>(ast));
    case ParameterPackAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ParameterPackAST*>(ast));
    case IdDeclaratorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<IdDeclaratorAST*>(ast));
    case NestedDeclaratorAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NestedDeclaratorAST*>(ast));
    default:
      cxx_runtime_error("unexpected CoreDeclarator");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<CoreDeclaratorAST>(AST* ast)
    -> CoreDeclaratorAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case BitfieldDeclaratorAST::Kind:
    case ParameterPackAST::Kind:
    case IdDeclaratorAST::Kind:
    case NestedDeclaratorAST::Kind:
      return static_cast<CoreDeclaratorAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, DeclaratorChunkAST* ast) {
  switch (ast->kind()) {
    case FunctionDeclaratorChunkAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<FunctionDeclaratorChunkAST*>(ast));
    case ArrayDeclaratorChunkAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ArrayDeclaratorChunkAST*>(ast));
    default:
      cxx_runtime_error("unexpected DeclaratorChunk");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<DeclaratorChunkAST>(AST* ast)
    -> DeclaratorChunkAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case FunctionDeclaratorChunkAST::Kind:
    case ArrayDeclaratorChunkAST::Kind:
      return static_cast<DeclaratorChunkAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, UnqualifiedIdAST* ast) {
  switch (ast->kind()) {
    case NameIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NameIdAST*>(ast));
    case DestructorIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DestructorIdAST*>(ast));
    case DecltypeIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DecltypeIdAST*>(ast));
    case PackIndexIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PackIndexIdAST*>(ast));
    case OperatorFunctionIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<OperatorFunctionIdAST*>(ast));
    case LiteralOperatorIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<LiteralOperatorIdAST*>(ast));
    case ConversionFunctionIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ConversionFunctionIdAST*>(ast));
    case SimpleTemplateIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SimpleTemplateIdAST*>(ast));
    case LiteralOperatorTemplateIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<LiteralOperatorTemplateIdAST*>(ast));
    case OperatorFunctionTemplateIdAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<OperatorFunctionTemplateIdAST*>(ast));
    default:
      cxx_runtime_error("unexpected UnqualifiedId");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<UnqualifiedIdAST>(AST* ast)
    -> UnqualifiedIdAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case NameIdAST::Kind:
    case DestructorIdAST::Kind:
    case DecltypeIdAST::Kind:
    case PackIndexIdAST::Kind:
    case OperatorFunctionIdAST::Kind:
    case LiteralOperatorIdAST::Kind:
    case ConversionFunctionIdAST::Kind:
    case SimpleTemplateIdAST::Kind:
    case LiteralOperatorTemplateIdAST::Kind:
    case OperatorFunctionTemplateIdAST::Kind:
      return static_cast<UnqualifiedIdAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, NestedNameSpecifierAST* ast) {
  switch (ast->kind()) {
    case GlobalNestedNameSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<GlobalNestedNameSpecifierAST*>(ast));
    case SimpleNestedNameSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SimpleNestedNameSpecifierAST*>(ast));
    case DecltypeNestedNameSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DecltypeNestedNameSpecifierAST*>(ast));
    case PackIndexNestedNameSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<PackIndexNestedNameSpecifierAST*>(ast));
    case TemplateNestedNameSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TemplateNestedNameSpecifierAST*>(ast));
    default:
      cxx_runtime_error("unexpected NestedNameSpecifier");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<NestedNameSpecifierAST>(AST* ast)
    -> NestedNameSpecifierAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case GlobalNestedNameSpecifierAST::Kind:
    case SimpleNestedNameSpecifierAST::Kind:
    case DecltypeNestedNameSpecifierAST::Kind:
    case PackIndexNestedNameSpecifierAST::Kind:
    case TemplateNestedNameSpecifierAST::Kind:
      return static_cast<NestedNameSpecifierAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, FunctionBodyAST* ast) {
  switch (ast->kind()) {
    case DefaultFunctionBodyAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DefaultFunctionBodyAST*>(ast));
    case CompoundStatementFunctionBodyAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CompoundStatementFunctionBodyAST*>(ast));
    case TryStatementFunctionBodyAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TryStatementFunctionBodyAST*>(ast));
    case DeleteFunctionBodyAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DeleteFunctionBodyAST*>(ast));
    default:
      cxx_runtime_error("unexpected FunctionBody");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<FunctionBodyAST>(AST* ast)
    -> FunctionBodyAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case DefaultFunctionBodyAST::Kind:
    case CompoundStatementFunctionBodyAST::Kind:
    case TryStatementFunctionBodyAST::Kind:
    case DeleteFunctionBodyAST::Kind:
      return static_cast<FunctionBodyAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, TemplateArgumentAST* ast) {
  switch (ast->kind()) {
    case TypeTemplateArgumentAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeTemplateArgumentAST*>(ast));
    case ExpressionTemplateArgumentAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ExpressionTemplateArgumentAST*>(ast));
    default:
      cxx_runtime_error("unexpected TemplateArgument");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<TemplateArgumentAST>(AST* ast)
    -> TemplateArgumentAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case TypeTemplateArgumentAST::Kind:
    case ExpressionTemplateArgumentAST::Kind:
      return static_cast<TemplateArgumentAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, ExceptionSpecifierAST* ast) {
  switch (ast->kind()) {
    case ThrowExceptionSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ThrowExceptionSpecifierAST*>(ast));
    case NoexceptSpecifierAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NoexceptSpecifierAST*>(ast));
    default:
      cxx_runtime_error("unexpected ExceptionSpecifier");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<ExceptionSpecifierAST>(AST* ast)
    -> ExceptionSpecifierAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case ThrowExceptionSpecifierAST::Kind:
    case NoexceptSpecifierAST::Kind:
      return static_cast<ExceptionSpecifierAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, RequirementAST* ast) {
  switch (ast->kind()) {
    case SimpleRequirementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SimpleRequirementAST*>(ast));
    case CompoundRequirementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CompoundRequirementAST*>(ast));
    case TypeRequirementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeRequirementAST*>(ast));
    case NestedRequirementAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NestedRequirementAST*>(ast));
    default:
      cxx_runtime_error("unexpected Requirement");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<RequirementAST>(AST* ast)
    -> RequirementAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case SimpleRequirementAST::Kind:
    case CompoundRequirementAST::Kind:
    case TypeRequirementAST::Kind:
    case NestedRequirementAST::Kind:
      return static_cast<RequirementAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, NewInitializerAST* ast) {
  switch (ast->kind()) {
    case NewParenInitializerAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NewParenInitializerAST*>(ast));
    case NewBracedInitializerAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<NewBracedInitializerAST*>(ast));
    default:
      cxx_runtime_error("unexpected NewInitializer");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<NewInitializerAST>(AST* ast)
    -> NewInitializerAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case NewParenInitializerAST::Kind:
    case NewBracedInitializerAST::Kind:
      return static_cast<NewInitializerAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, MemInitializerAST* ast) {
  switch (ast->kind()) {
    case ParenMemInitializerAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ParenMemInitializerAST*>(ast));
    case BracedMemInitializerAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<BracedMemInitializerAST*>(ast));
    default:
      cxx_runtime_error("unexpected MemInitializer");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<MemInitializerAST>(AST* ast)
    -> MemInitializerAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case ParenMemInitializerAST::Kind:
    case BracedMemInitializerAST::Kind:
      return static_cast<MemInitializerAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, LambdaCaptureAST* ast) {
  switch (ast->kind()) {
    case ThisLambdaCaptureAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ThisLambdaCaptureAST*>(ast));
    case DerefThisLambdaCaptureAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<DerefThisLambdaCaptureAST*>(ast));
    case SimpleLambdaCaptureAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SimpleLambdaCaptureAST*>(ast));
    case RefLambdaCaptureAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<RefLambdaCaptureAST*>(ast));
    case RefInitLambdaCaptureAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<RefInitLambdaCaptureAST*>(ast));
    case InitLambdaCaptureAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<InitLambdaCaptureAST*>(ast));
    default:
      cxx_runtime_error("unexpected LambdaCapture");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<LambdaCaptureAST>(AST* ast)
    -> LambdaCaptureAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case ThisLambdaCaptureAST::Kind:
    case DerefThisLambdaCaptureAST::Kind:
    case SimpleLambdaCaptureAST::Kind:
    case RefLambdaCaptureAST::Kind:
    case RefInitLambdaCaptureAST::Kind:
    case InitLambdaCaptureAST::Kind:
      return static_cast<LambdaCaptureAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, ExceptionDeclarationAST* ast) {
  switch (ast->kind()) {
    case EllipsisExceptionDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<EllipsisExceptionDeclarationAST*>(ast));
    case TypeExceptionDeclarationAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<TypeExceptionDeclarationAST*>(ast));
    default:
      cxx_runtime_error("unexpected ExceptionDeclaration");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<ExceptionDeclarationAST>(AST* ast)
    -> ExceptionDeclarationAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case EllipsisExceptionDeclarationAST::Kind:
    case TypeExceptionDeclarationAST::Kind:
      return static_cast<ExceptionDeclarationAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, AttributeSpecifierAST* ast) {
  switch (ast->kind()) {
    case CxxAttributeAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<CxxAttributeAST*>(ast));
    case GccAttributeAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<GccAttributeAST*>(ast));
    case AlignasAttributeAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AlignasAttributeAST*>(ast));
    case AlignasTypeAttributeAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AlignasTypeAttributeAST*>(ast));
    case AsmAttributeAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<AsmAttributeAST*>(ast));
    default:
      cxx_runtime_error("unexpected AttributeSpecifier");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<AttributeSpecifierAST>(AST* ast)
    -> AttributeSpecifierAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case CxxAttributeAST::Kind:
    case GccAttributeAST::Kind:
    case AlignasAttributeAST::Kind:
    case AlignasTypeAttributeAST::Kind:
    case AsmAttributeAST::Kind:
      return static_cast<AttributeSpecifierAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

template <typename Visitor>
auto visit(Visitor&& visitor, AttributeTokenAST* ast) {
  switch (ast->kind()) {
    case ScopedAttributeTokenAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<ScopedAttributeTokenAST*>(ast));
    case SimpleAttributeTokenAST::Kind:
      return std::invoke(std::forward<Visitor>(visitor),
                         static_cast<SimpleAttributeTokenAST*>(ast));
    default:
      cxx_runtime_error("unexpected AttributeToken");
  }  // switch
}

template <>
[[nodiscard]] inline auto ast_cast<AttributeTokenAST>(AST* ast)
    -> AttributeTokenAST* {
  if (!ast) return nullptr;
  switch (ast->kind()) {
    case ScopedAttributeTokenAST::Kind:
    case SimpleAttributeTokenAST::Kind:
      return static_cast<AttributeTokenAST*>(ast);
    default:
      return nullptr;
  }  // switch
}

[[nodiscard]] inline auto is_prvalue(ExpressionAST* expr) -> bool {
  if (!expr) return false;
  return expr->valueCategory == ValueCategory::kPrValue;
}

[[nodiscard]] inline auto is_lvalue(ExpressionAST* expr) -> bool {
  if (!expr) return false;
  return expr->valueCategory == ValueCategory::kLValue;
}

[[nodiscard]] inline auto is_xvalue(ExpressionAST* expr) -> bool {
  if (!expr) return false;
  return expr->valueCategory == ValueCategory::kXValue;
}

[[nodiscard]] inline auto is_glvalue(ExpressionAST* expr) -> bool {
  if (!expr) return false;
  return expr->valueCategory == ValueCategory::kLValue ||
         expr->valueCategory == ValueCategory::kXValue;
}

}  // namespace cxx
