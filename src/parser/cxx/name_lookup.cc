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
#include <cxx/builtin_signature.h>
#include <cxx/const_value.h>
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/memory_layout.h>
#include <cxx/name_lookup.h>
#include <cxx/names.h>
#include <cxx/scope.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/util.h>
#include <cxx/views/symbols.h>

#include <memory_resource>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace cxx {
namespace {
struct AssociatedNamespaceCollector {
  TranslationUnit* unit = nullptr;
  std::vector<NamespaceSymbol*>& namespaces;
  std::vector<ClassSymbol*>& classes;
  std::vector<const Type*>& visited;
  std::vector<ClassSymbol*> derivedClasses;

  void collect(const Type* type) {
    if (!type) return;
    if (std::ranges::contains(visited, type)) return;
    visited.push_back(type);
    visit(*this, type);
  }

  void addNamespace(NamespaceSymbol* ns) {
    if (!ns) return;
    while (ns->isInline()) {
      auto parent = ns->enclosingNamespace();
      if (!parent) break;
      ns = parent;
    }
    for (auto current : inlineNamespaceSet(ns)) {
      if (std::ranges::contains(namespaces, current)) continue;
      namespaces.push_back(current);
    }
  }

  void addEnclosingClass(const Symbol* symbol) {
    if (auto cls = symbol_cast<ClassSymbol>(symbol->parent())) {
      cls = cls->resolvedDefinition();
      addClass(cls);
      addNamespace(cls->enclosingNamespace());
    }
  }

  void addClass(ClassSymbol* cls) {
    if (cls && !std::ranges::contains(classes, cls)) classes.push_back(cls);
  }

  void collectTemplateArgument(Symbol* symbol) {
    if (!symbol) return;
    if (auto pack = symbol_cast<ParameterPackSymbol>(symbol)) {
      for (auto element : pack->elements()) collectTemplateArgument(element);
      return;
    }
    if (!is_type(symbol)) return;
    if (template_declaration_of(symbol)) {
      addEnclosingClass(symbol);
      addNamespace(symbol->enclosingNamespace());
      return;
    }
    collect(symbol->type());
  }

  void collect(const TemplateArgument& argument) {
    if (auto type = std::get_if<const Type*>(&argument)) collect(*type);
    if (auto symbol = std::get_if<Symbol*>(&argument))
      collectTemplateArgument(*symbol);
  }

  void addBaseClasses(ClassSymbol* derived) {
    if (std::ranges::contains(derivedClasses, derived)) return;
    derivedClasses.push_back(derived);
    for (auto base : derived->baseClasses()) {
      auto baseClass = symbol_cast<ClassSymbol>(base->symbol());
      if (!baseClass) continue;
      baseClass = baseClass->resolvedDefinition();
      addClass(baseClass);
      addNamespace(baseClass->enclosingNamespace());
      addBaseClasses(baseClass);
    }
  }

  void operator()(const QualType* type) { collect(type->elementType()); }

  void operator()(const PointerType* type) { collect(type->elementType()); }
  void operator()(const LvalueReferenceType* type) {
    collect(type->elementType());
  }

  void operator()(const RvalueReferenceType* type) {
    collect(type->elementType());
  }

  void operator()(const BoundedArrayType* type) {
    collect(type->elementType());
  }

  void operator()(const UnboundedArrayType* type) {
    collect(type->elementType());
  }

  void operator()(const ClassType* type) {
    auto classSymbol = type->symbol();
    if (!classSymbol) return;
    classSymbol = classSymbol->resolvedDefinition();
    addClass(classSymbol);
    addEnclosingClass(classSymbol);

    addNamespace(classSymbol->enclosingNamespace());

    addBaseClasses(classSymbol);

    for (const auto& arg : classSymbol->templateArguments()) collect(arg);
  }

  void operator()(const EnumType* type) {
    if (auto sym = type->symbol()) {
      addEnclosingClass(sym);
      addNamespace(sym->enclosingNamespace());
    }
  }

  void operator()(const ScopedEnumType* type) {
    if (auto sym = type->symbol()) {
      addEnclosingClass(sym);
      addNamespace(sym->enclosingNamespace());
    }
  }

  void operator()(const FunctionType* type) {
    collect(type->returnType());
    for (auto paramType : type->parameterTypes()) collect(paramType);
  }

  void operator()(const MemberObjectPointerType* type) {
    collect(type->classType());
    collect(type->elementType());
  }

  void operator()(const MemberFunctionPointerType* type) {
    collect(type->classType());
    collect(type->functionType());
  }

  void operator()(const BlockPointerType* type) {
    collect(type->functionType());
  }

  void operator()(const Type*) {}
};
}  // namespace

namespace {
template <typename Predicate>
void collectQualifiedNamespaceDeclarations(NamespaceSymbol* scope,
                                           const Name* name, Predicate accept,
                                           std::vector<Symbol*>& found,
                                           VisitedScopes& visited) {
  if (!scope || visited.contains(scope)) return;
  auto inlineSet = inlineNamespaceSet(scope);

  const auto start = found.size();
  for (auto ns : inlineSet) {
    if (visited.contains(ns)) continue;
    VisitedScopes directVisited;
    if (auto symbol =
            detail::searchScope(ns, name, directVisited, accept, false))
      found.push_back(symbol);
  }
  for (auto ns : inlineSet) {
    visited.insert(ns);
  }
  if (found.size() != start) return;

  for (auto ns : inlineSet) {
    for (auto directive : ns->usingDirectives()) {
      collectQualifiedNamespaceDeclarations(
          symbol_cast<NamespaceSymbol>(directive), name, accept, found,
          visited);
    }
  }
}

[[nodiscard]] auto declaresSameEntity(Symbol* first, Symbol* second) -> bool {
  if (first == second) return true;
  auto ns = resolve_namespace_alias(first);
  if (ns && ns == resolve_namespace_alias(second)) return true;
  if (!is_type(first) || !is_type(second)) return false;
  return first->type() == second->type();
}

auto uniqueLookupDeclaration(std::span<Symbol* const> found) -> Symbol* {
  if (found.empty()) return nullptr;
  auto first = found.front();
  for (auto symbol : found) {
    if (!declaresSameEntity(first, symbol)) return nullptr;
  }
  return first;
}

auto lookupNamespaceHelper(ScopeSymbol* scope, const Identifier* id,
                           VisitedScopes& visited) -> NamespaceSymbol* {
  std::vector<Symbol*> found;
  collectQualifiedNamespaceDeclarations(
      symbol_cast<NamespaceSymbol>(scope), id,
      [](Symbol* symbol) { return resolve_namespace_alias(symbol) != nullptr; },
      found, visited);
  return resolve_namespace_alias(uniqueLookupDeclaration(found));
}

[[nodiscard]] auto lookupTypeInScopeMembers(ScopeSymbol* scope,
                                            const Identifier* id,
                                            bool tagsAreTypes,
                                            bool discardHiddenClassNames)
    -> Symbol* {
  Symbol* fallback = nullptr;
  bool foundOtherDeclaration = false;
  for (auto candidate : scope->find(id)) {
    if (candidate->isHidden()) continue;

    if (auto u = symbol_cast<UsingDeclarationSymbol>(candidate);
        u && u->target()) {
      candidate = resolve_using_declaration(candidate);
    }

    if (is_type(candidate) || candidate->isNamespaceName()) {
      if (!tagsAreTypes && (symbol_cast<ClassSymbol>(candidate) ||
                            symbol_cast<EnumSymbol>(candidate) ||
                            symbol_cast<ScopedEnumSymbol>(candidate)))
        continue;

      if (symbol_cast<TypeAliasSymbol>(candidate)) return candidate;
      if (!fallback) fallback = candidate;
    } else if (bindsName(candidate)) {
      foundOtherDeclaration = true;
    }
  }

  if (discardHiddenClassNames && foundOtherDeclaration &&
      is_class_or_enum_declaration(fallback))
    return nullptr;

  return fallback;
}

auto lookupTypeHelper(ScopeSymbol* scope, const Identifier* id,
                      VisitedScopes& visited, bool tagsAreTypes = true,
                      bool discardHiddenClassNames = false,
                      bool followUsingDirectives = true,
                      bool* ambiguous = nullptr,
                      NameUse use = NameUse::kOrdinary) -> Symbol* {
  if (auto cls = symbol_cast<ClassSymbol>(scope)) {
    scope = cls->resolvedDefinition();
  }

  if (!visited.insert(scope)) return nullptr;

  if (auto found = lookupTypeInScopeMembers(scope, id, tagsAreTypes,
                                            discardHiddenClassNames))
    return found;

  auto accept = [tagsAreTypes](Symbol* symbol) {
    if (!is_type(symbol) && !symbol->isNamespaceName()) return false;
    return tagsAreTypes || !is_class_or_enum_declaration(symbol);
  };
  if (auto classSymbol = symbol_cast<ClassSymbol>(scope)) {
    auto result = lookupClassMember(classSymbol, id, accept);
    if (result.ambiguous && use == NameUse::kTemplateName &&
        result.injectedClassTemplate)
      return result.injectedClassTemplate;
    if (ambiguous) *ambiguous = result.ambiguous;
    return result.ambiguous ? nullptr : result.symbol;
  }

  if (followUsingDirectives) {
    std::vector<Symbol*> found;
    VisitedScopes namespaceVisited;
    collectQualifiedNamespaceDeclarations(symbol_cast<NamespaceSymbol>(scope),
                                          id, accept, found, namespaceVisited);
    auto result = uniqueLookupDeclaration(found);
    if (ambiguous && !found.empty() && !result) *ambiguous = true;
    return result;
  }

  return nullptr;
}

auto resolveTypeScope(Symbol* symbol) -> ScopeSymbol* {
  if (!symbol) return nullptr;

  switch (symbol->kind()) {
    case SymbolKind::kNamespace:
    case SymbolKind::kClass:
    case SymbolKind::kEnum:
    case SymbolKind::kScopedEnum:
      return symbol->asScopeSymbol();

    case SymbolKind::kNamespaceAlias:
      return resolve_namespace_alias(symbol);

    case SymbolKind::kInjectedClassName: {
      auto injected = symbol_cast<InjectedClassNameSymbol>(symbol);
      return injected->classSymbol();
    }

    case SymbolKind::kTypeAlias: {
      auto alias = symbol_cast<TypeAliasSymbol>(symbol);
      auto aliasedType = unqualified_type(alias->type());
      if (auto ct = type_cast<ClassType>(aliasedType)) return ct->symbol();
      return nullptr;
    }

    case SymbolKind::kUsingDeclaration: {
      auto ud = symbol_cast<UsingDeclarationSymbol>(symbol);
      if (!ud->target()) return nullptr;
      auto target = resolve_using_declaration(symbol);
      if (auto cls = symbol_cast<ClassSymbol>(target)) return cls;
      if (auto en = symbol_cast<EnumSymbol>(target)) return en;
      if (auto se = symbol_cast<ScopedEnumSymbol>(target)) return se;
      return nullptr;
    }

    default:
      return nullptr;
  }
}
}  // namespace

auto qualifiedLookupType(Symbol* scopeOrAlias, const Identifier* id,
                         bool* ambiguous, NameUse use) -> Symbol* {
  return qualifiedLookupType(resolveTypeScope(scopeOrAlias), id, ambiguous,
                             use);
}

auto qualifiedLookupType(ScopeSymbol* scope, const Identifier* id,
                         bool* ambiguous, NameUse use) -> Symbol* {
  if (ambiguous) *ambiguous = false;
  if (!scope) return nullptr;
  VisitedScopes visited;
  if (auto ns = symbol_cast<NamespaceSymbol>(scope)) {
    std::vector<Symbol*> found;
    collectQualifiedNamespaceDeclarations(
        ns, id,
        [](Symbol* symbol) {
          return is_type(symbol) || symbol->isNamespaceName();
        },
        found, visited);
    auto result = uniqueLookupDeclaration(found);
    if (ambiguous) *ambiguous = !found.empty() && !result;
    return result;
  }
  return lookupTypeHelper(scope, id, visited, true, false, true, ambiguous,
                          use);
}

auto qualifiedLookupNamespace(Symbol* scopeOrAlias, const Identifier* id)
    -> NamespaceSymbol* {
  auto base = resolve_namespace_alias(scopeOrAlias);
  if (!base) return nullptr;
  VisitedScopes visited;
  return lookupNamespaceHelper(base, id, visited);
}

auto lookupStandardLibraryType(TranslationUnit* unit, WellKnownName name)
    -> Symbol* {
  auto control = unit->control();
  auto stdNamespace = qualifiedLookupNamespace(
      unit->globalScope(), control->getIdentifier(WellKnownName::T_STD));
  if (!stdNamespace) return nullptr;
  return qualifiedLookup(stdNamespace, control->getIdentifier(name),
                         [](Symbol* symbol) { return is_type(symbol); });
}

namespace {
auto isContainedBy(NamespaceSymbol* ns, ScopeSymbol* scope) -> bool {
  for (auto parent = ns->parent(); parent; parent = parent->parent()) {
    if (parent == scope) return true;
  }
  return false;
}

using NominatedNamespaces =
    InsertionOrderedSet<NamespaceSymbol*,
                        std::pmr::polymorphic_allocator<NamespaceSymbol*>>;

void collectActiveNominatedNamespaces(ScopeSymbol* scope,
                                      NominatedNamespaces& out) {
  for (auto directive : scope->usingDirectives()) {
    auto ns = symbol_cast<NamespaceSymbol>(directive);
    if (!ns) continue;
    if (!out.insert(ns)) continue;
    collectActiveNominatedNamespaces(ns, out);
  }
}

[[nodiscard]] auto keepFirstDeclarationOfEachEntity(std::span<Symbol*> found)
    -> std::span<Symbol*> {
  std::size_t kept = 0;
  for (auto symbol : found) {
    auto previous = found.first(kept);
    if (std::ranges::contains(previous, symbol->canonical(),
                              &Symbol::canonical))
      continue;
    found[kept++] = symbol;
  }
  return found.first(kept);
}

auto mergeDeclarations(Control* control, ScopeSymbol* scope, const Name* name,
                       std::span<Symbol*> declarations, bool* ambiguous)
    -> Symbol* {
  auto found = keepFirstDeclarationOfEachEntity(declarations);

  if (found.size() == 1) return found.front();

  std::pmr::vector<FunctionSymbol*> functions{control->scratchMemory()};
  for (auto symbol : found) {
    if (!symbol_cast<FunctionSymbol>(symbol) &&
        !symbol_cast<OverloadSetSymbol>(symbol)) {
      if (ambiguous) *ambiguous = true;
      return found.front();
    }

    for (auto func : views::each_function(symbol)) {
      auto canonical = func->canonical();
      if (!std::ranges::contains(functions, canonical))
        functions.push_back(canonical);
    }
  }

  auto merged = control->newOverloadSetSymbol(scope, found.front()->location());
  merged->setName(name);
  for (auto func : functions) merged->addFunction(func);
  return merged;
}

struct LookupMatches {
  Symbol* first = nullptr;
  std::pmr::vector<Symbol*> rest;

  explicit LookupMatches(std::pmr::memory_resource* memory) : rest{memory} {}

  void add(Symbol* symbol) {
    if (!first) {
      first = symbol;
      return;
    }
    if (rest.empty()) rest.push_back(first);
    rest.push_back(symbol);
  }
};

[[nodiscard]] auto lookupTypeInScope(ScopeSymbol* scope, const Identifier* id,
                                     bool tagsAreTypes,
                                     bool discardHiddenClassNames,
                                     bool& ambiguous) -> Symbol* {
  if (!scope->isClass())
    return lookupTypeInScopeMembers(scope, id, tagsAreTypes,
                                    discardHiddenClassNames);
  VisitedScopes visited;
  return lookupTypeHelper(scope, id, visited, tagsAreTypes,
                          discardHiddenClassNames, false, &ambiguous);
}

}  // namespace

auto unqualifiedLookupType(Control* control, Scope* lexicalScope,
                           const Identifier* id, bool tagsAreTypes,
                           bool discardHiddenClassNames, bool* ambiguous)
    -> Symbol* {
  if (ambiguous) *ambiguous = false;
  std::optional<NominatedNamespaces> nominated;
  for (auto sc = lexicalScope; sc; sc = sc->parent) {
    auto scope = sc->symbol;
    if (!scope) continue;
    if (!scope->usingDirectives().empty()) {
      if (!nominated) nominated.emplace(control->scratchMemory());
      collectActiveNominatedNamespaces(scope, *nominated);
    }
    const bool hasNominated = nominated && !nominated->empty();
    if (!hasNominated && !scope->isClass()) {
      if (auto symbol = lookupTypeInScopeMembers(scope, id, tagsAreTypes,
                                                 discardHiddenClassNames))
        return symbol;
      continue;
    }
    LookupMatches matches{control->scratchMemory()};
    bool ambiguousInScope = false;
    if (auto symbol = lookupTypeInScope(
            scope, id, tagsAreTypes, discardHiddenClassNames, ambiguousInScope))
      matches.add(symbol);
    if (hasNominated) {
      for (auto ns : *nominated) {
        if (!isContainedBy(ns, scope)) continue;
        if (auto symbol =
                lookupTypeInScope(ns, id, tagsAreTypes, discardHiddenClassNames,
                                  ambiguousInScope))
          matches.add(symbol);
      }
    }
    if (!ambiguousInScope && !matches.first) continue;
    if (matches.rest.empty()) {
      if (ambiguous) *ambiguous = ambiguousInScope;
      return ambiguousInScope ? nullptr : matches.first;
    }
    auto result = uniqueLookupDeclaration(matches.rest);
    if (ambiguous) *ambiguous = ambiguousInScope || !result;
    return ambiguousInScope ? nullptr : result;
  }
  return nullptr;
}

auto discardTypeAliasOfFoundType(Symbol* found) -> Symbol* {
  auto alias = symbol_cast<TypeAliasSymbol>(found);
  if (!alias || !alias->parent()) return found;
  for (auto candidate : alias->parent()->find(alias->name())) {
    if (candidate->isHidden()) continue;
    if (!is_class_or_enum_declaration(candidate)) continue;
    if (candidate->type() == alias->type()) return candidate;
  }
  return found;
}

auto qualifiedTypeOnlyLookup(Symbol* scopeOrAlias, const Identifier* id)
    -> Symbol* {
  return discardTypeAliasOfFoundType(
      qualifiedLookup(scopeOrAlias, id, is_type));
}

namespace {
[[nodiscard]] auto typeOnlySearch(ScopeSymbol* scope, const Identifier* id,
                                  VisitedScopes& visited) -> Symbol* {
  return discardTypeAliasOfFoundType(
      detail::searchScope(scope, id, visited, is_type));
}

[[nodiscard]] auto isNearestNamespaceOrBlockScope(ScopeSymbol* scope) -> bool {
  return scope->isNamespace() || scope->isBlock();
}

template <typename IsLastScope>
[[nodiscard]] auto typeOnlyLookup(Scope* lexicalScope, const Identifier* id,
                                  IsLastScope isLastScope) -> Symbol* {
  VisitedScopes visited;
  for (auto sc = lexicalScope; sc; sc = sc->parent) {
    if (!sc->symbol) continue;
    if (auto found = typeOnlySearch(sc->symbol, id, visited)) return found;
    if (isLastScope(sc->symbol)) break;
  }
  return nullptr;
}
}  // namespace

auto unqualifiedTypeOnlyLookup(Scope* lexicalScope, const Identifier* id)
    -> Symbol* {
  return typeOnlyLookup(lexicalScope, id, [](ScopeSymbol*) { return false; });
}

auto friendTypeOnlyLookup(Scope* lexicalScope, const Identifier* id)
    -> Symbol* {
  return typeOnlyLookup(lexicalScope, id, isNearestNamespaceOrBlockScope);
}

auto unqualifiedLookupNamespace(Control* control, Scope* lexicalScope,
                                const Identifier* id) -> NamespaceSymbol* {
  NominatedNamespaces nominated{control->scratchMemory()};
  for (auto sc = lexicalScope; sc; sc = sc->parent) {
    if (!sc->symbol) continue;
    collectActiveNominatedNamespaces(sc->symbol, nominated);
    std::pmr::vector<Symbol*> found{control->scratchMemory()};
    auto search = [&](ScopeSymbol* scope) {
      for (auto candidate : scope->find(id))
        if (auto ns = resolve_namespace_alias(candidate)) found.push_back(ns);
    };
    search(sc->symbol);
    for (auto ns : nominated)
      if (isContainedBy(ns, sc->symbol)) search(ns);
    if (!found.empty())
      return resolve_namespace_alias(uniqueLookupDeclaration(found));
  }
  return nullptr;
}

namespace {

template <typename Predicate>
[[nodiscard]] auto searchNonClassScope(Control* control, ScopeSymbol* scope,
                                       const Name* name, Predicate accept,
                                       NominatedNamespaces& nominated,
                                       VisitedScopes& visited, bool* ambiguous)
    -> Symbol* {
  if (!scope->usingDirectives().empty())
    collectActiveNominatedNamespaces(scope, nominated);

  LookupMatches matches{control->scratchMemory()};

  if (auto symbol = detail::searchScope(scope, name, visited, accept, false))
    matches.add(symbol);

  for (auto ns : nominated) {
    if (!isContainedBy(ns, scope)) continue;
    if (auto symbol = detail::searchScope(ns, name, visited, accept, false))
      matches.add(symbol);
  }

  if (!matches.first) return nullptr;
  if (matches.rest.empty()) return matches.first;

  return mergeDeclarations(control, scope, name, matches.rest, ambiguous);
}

}  // namespace

auto unqualifiedLookupIncludingInlineNamespaces(
    Control* control, Scope* lexicalScope, const Name* name,
    bool skipClassNames, bool* ambiguous, NameUse use) -> Symbol* {
  if (!name) return nullptr;

  auto accept = [skipClassNames](Symbol* symbol) {
    return !skipClassNames || !symbol_cast<ClassSymbol>(symbol);
  };

  std::optional<NominatedNamespaces> nominated;
  std::optional<VisitedScopes> visited;

  for (auto sc = lexicalScope; sc; sc = sc->parent) {
    auto scope = sc->symbol;
    if (!scope) continue;

    if (auto cls = symbol_cast<ClassSymbol>(scope)) {
      auto result = lookupClassMember(cls, name, accept);
      if (result.ambiguous && use == NameUse::kTemplateName &&
          result.injectedClassTemplate)
        return result.injectedClassTemplate;
      if (result.ambiguous) {
        if (ambiguous) *ambiguous = true;
        return ambiguous ? result.symbol : nullptr;
      }
      if (result.symbol) return result.symbol;
      continue;
    }

    if (!scope->usingDirectives().empty()) {
      if (!nominated) nominated.emplace(control->scratchMemory());
      collectActiveNominatedNamespaces(scope, *nominated);
    }

    if (!nominated || nominated->empty()) {
      if (!scope->hasAnonymousObjectMembers()) {
        if (auto symbol = detail::searchScopeMembers(scope, name, accept))
          return symbol;
        continue;
      }
      if (!visited) visited.emplace();
      if (auto symbol =
              detail::searchScope(scope, name, *visited, accept, false))
        return symbol;
      continue;
    }

    if (!visited) visited.emplace();
    if (auto symbol = searchNonClassScope(control, scope, name, accept,
                                          *nominated, *visited, ambiguous))
      return symbol;
  }

  return nullptr;
}

auto unqualifiedNonMemberLookup(Control* control, ScopeSymbol* scope,
                                const Name* name) -> Symbol* {
  if (!name) return nullptr;

  auto accept = [](Symbol*) { return true; };

  NominatedNamespaces nominated{control->scratchMemory()};
  VisitedScopes visited;

  for (; scope; scope = scope->parent()) {
    if (scope->isClass()) continue;
    if (auto symbol = searchNonClassScope(control, scope, name, accept,
                                          nominated, visited, nullptr))
      return symbol;
  }

  return nullptr;
}

auto qualifiedLookupIncludingInlineNamespaces(Control* control,
                                              Symbol* scopeOrAlias,
                                              const Name* name, bool* ambiguous)
    -> Symbol* {
  auto ns = resolve_namespace_alias(scopeOrAlias);
  if (!ns) {
    if (auto cls = symbol_cast<ClassSymbol>(resolveTypeScope(scopeOrAlias))) {
      auto result = lookupClassMember(cls, name, [](Symbol*) { return true; });
      if (ambiguous) *ambiguous = result.ambiguous;
      return result.ambiguous && !ambiguous ? nullptr : result.symbol;
    }
    return qualifiedLookup(scopeOrAlias, name);
  }
  std::vector<Symbol*> found;
  VisitedScopes visited;
  collectQualifiedNamespaceDeclarations(
      ns, name, [](Symbol*) { return true; }, found, visited);
  if (found.empty()) return nullptr;
  bool isAmbiguous = false;
  auto result = mergeDeclarations(control, ns, name, found, &isAmbiguous);
  if (ambiguous) *ambiguous = isAmbiguous;
  return isAmbiguous && !ambiguous ? nullptr : result;
}

auto designatedFunction(Symbol* symbol) -> FunctionSymbol* {
  if (auto function = symbol_cast<FunctionSymbol>(symbol)) return function;

  auto overloadSet = symbol_cast<OverloadSetSymbol>(symbol);
  if (!overloadSet) return nullptr;

  const auto functions = overloadSet->functions();
  if (std::ranges::size(functions) != 1) return nullptr;

  auto function = *functions.begin();
  if (function->isTemplatePattern()) return nullptr;

  return function;
}

auto inlineNamespaceSet(NamespaceSymbol* namespaceSymbol)
    -> std::vector<NamespaceSymbol*> {
  std::vector<NamespaceSymbol*> result;
  if (!namespaceSymbol) return result;

  result.push_back(namespaceSymbol);

  for (std::size_t i = 0; i < result.size(); ++i) {
    auto ns = result[i];
    for (auto directive : ns->usingDirectives()) {
      auto nested = symbol_cast<NamespaceSymbol>(directive);
      if (!nested || !nested->isInline() || nested->parent() != ns) continue;
      if (std::ranges::contains(result, nested)) continue;
      result.push_back(nested);
    }
  }

  return result;
}

auto bindsName(Symbol* symbol) -> bool {
  if (!symbol) return false;

  if (auto function = symbol_cast<FunctionSymbol>(symbol))
    return !function->canonical()->isHidden();

  if (auto overloadSet = symbol_cast<OverloadSetSymbol>(symbol)) {
    const auto& functions = overloadSet->declaredFunctions();
    if (functions.empty()) return true;
    return std::ranges::any_of(functions, bindsName);
  }

  return true;
}

void addOverloadCandidate(OverloadCandidateSet& candidates,
                          FunctionSymbol* function) {
  if (!function) return;
  if (function->isSpecialization()) return;
  candidates.insert(function->canonical());
}

void addLookupCandidates(OverloadCandidateSet& candidates, Symbol* found) {
  auto overloadSet = symbol_cast<OverloadSetSymbol>(found);
  if (!overloadSet) {
    for (auto function : views::each_function(found))
      addOverloadCandidate(candidates, function);
    return;
  }

  const auto& declaredFunctions = overloadSet->declaredFunctions();
  for (auto function : declaredFunctions) {
    if (!bindsName(function)) continue;
    addOverloadCandidate(candidates, function);
  }

  for (auto function :
       overloadSet->functions() | std::views::drop(declaredFunctions.size()))
    addOverloadCandidate(candidates, function);
}

void addLookupCandidates(std::vector<FunctionSymbol*>& candidates,
                         Symbol* found) {
  OverloadCandidateSet distinct{std::move(candidates)};
  addLookupCandidates(distinct, found);
  candidates = std::move(distinct).take();
}

auto argumentDependentLookup(TranslationUnit* unit, const Name* name,
                             std::span<const Type* const> argumentTypes)
    -> std::vector<FunctionSymbol*> {
  if (!name) return {};

  OverloadCandidateSet result;
  std::vector<NamespaceSymbol*> namespaces;
  std::vector<ClassSymbol*> classes;
  std::vector<const Type*> visited;

  AssociatedNamespaceCollector collector{unit, namespaces, classes, visited};
  for (auto argType : argumentTypes) {
    auto argClassType =
        type_cast<ClassType>(unit->typeTraits().remove_cvref(argType));
    if (argClassType)
      unit->typeTraits().require_complete_class(argClassType->symbol());
    collector.collect(argType);
  }

  const auto isFriendOfAssociatedClass = [&classes](FunctionSymbol* function) {
    if (!function->isFriend()) return false;
    auto befriending = symbol_cast<ClassSymbol>(function->parent());
    return befriending && std::ranges::contains(classes, befriending);
  };

  for (auto ns : namespaces) {
    for (auto symbol : ns->find(name)) {
      for (auto func : views::each_function(symbol)) {
        if (!func->templateDeclaration() && isDependent(unit, func->type()))
          continue;
        if (bindsName(func) ||
            std::ranges::any_of(func->canonical()->declarations(),
                                isFriendOfAssociatedClass))
          addOverloadCandidate(result, func);
      }
    }
  }

  return std::move(result).take();
}

auto isDeferredDependentLookupContext(TranslationUnit* unit,
                                      Symbol* lookupContext, ScopeSymbol* scope)
    -> bool {
  auto classSymbol = symbol_cast<ClassSymbol>(lookupContext);
  if (!classSymbol) return false;
  if (!isDependent(unit, classSymbol->type())) return false;
  if (classSymbol->isSpecialization()) return true;
  return !names_current_instantiation(classSymbol, scope);
}

auto isArgumentDependentCallee(Symbol* symbol) -> bool {
  auto overloadSet = symbol_cast<OverloadSetSymbol>(symbol);
  return overloadSet && overloadSet->declaredFunctions().empty() &&
         overloadSet->usingDeclarations().empty();
}

namespace {
void declareGlobalFunction(TranslationUnit* unit, ScopeSymbol* globalScope,
                           const Name* name, FunctionSymbol* function) {
  Binder binder{unit};
  auto overloadSet = binder.overloadSetFor(globalScope, name, {});
  overloadSet->addFunction(function);
}

}  // namespace

auto isPlacementAllocationFunction(TranslationUnit* unit,
                                   FunctionSymbol* function) -> bool {
  if (!function) return false;
  auto type = type_cast<FunctionType>(function->type());
  if (!type) return false;
  if (function->templateDeclaration() || function->isSpecialization())
    return true;
  if (type->isVariadic()) return true;
  const auto& parameters = type->parameterTypes();
  if (parameters.size() == 1) return false;
  if (parameters.size() == 2 &&
      unit->typeTraits().is_align_val_t(parameters[1]))
    return false;
  return true;
}

auto deallocationSignatureOf(TranslationUnit* unit, FunctionSymbol* fn)
    -> std::optional<DeallocationSignature> {
  if (!fn) return std::nullopt;
  auto funcType = type_cast<FunctionType>(fn->type());
  if (!funcType) return std::nullopt;
  if (funcType->isVariadic()) return std::nullopt;
  if (fn->templateDeclaration() || fn->isSpecialization()) return std::nullopt;

  const std::span parameterTypes{funcType->parameterTypes()};
  if (parameterTypes.empty()) return std::nullopt;

  auto traits = unit->typeTraits();

  auto firstParameter = type_cast<PointerType>(parameterTypes[0]);
  if (!firstParameter) return std::nullopt;

  DeallocationSignature signature;
  auto rest = parameterTypes.subspan(1);
  std::size_t index = 0;

  auto enclosingClass = fn->enclosingClass();

  if (!rest.empty() && enclosingClass &&
      traits.is_destroying_delete_t(rest[0])) {
    if (!traits.is_same(firstParameter->elementType(), enclosingClass->type()))
      return std::nullopt;
    signature.isDestroying = true;
    index = 1;
  } else if (!traits.is_void(firstParameter->elementType())) {
    return std::nullopt;
  }

  if (index < rest.size() &&
      traits.is_same(rest[index], unit->control()->getSizeType())) {
    signature.hasSize = true;
    ++index;
  }

  if (index < rest.size() && traits.is_align_val_t(rest[index])) {
    signature.hasAlignment = true;
    ++index;
  }

  if (index != rest.size()) return std::nullopt;

  return signature;
}

auto resolveUsualOperatorDelete(TranslationUnit* unit, ClassSymbol* classSymbol,
                                const Type* objectType, bool isArrayDelete,
                                DeallocationContext context)
    -> FunctionSymbol* {
  auto control = unit->control();
  const auto op =
      isArrayDelete ? TokenKind::T_DELETE_ARRAY : TokenKind::T_DELETE;
  auto name = control->getOperatorId(op);

  std::vector<std::pair<FunctionSymbol*, DeallocationSignature>> candidates;

  auto collect = [&](Symbol* declarations) {
    for (auto fn : views::each_function(declarations)) {
      auto signature = deallocationSignatureOf(unit, fn);
      if (!signature) continue;
      if (context != DeallocationContext::kDeleteExpression &&
          signature->isDestroying)
        continue;
      auto constraints = ASTRewriter::evaluateAssociatedConstraints(unit, fn);
      if (!constraints || !*constraints) continue;
      candidates.emplace_back(fn, *signature);
    }
  };

  auto inClassScope = false;

  if (classSymbol) {
    if (auto declarations =
            qualifiedLookup(classSymbol->resolvedDefinition(), name)) {
      inClassScope = true;
      collect(declarations);
    }
  }

  if (!inClassScope) {
    if (context == DeallocationContext::kArrayCookie) return nullptr;
    declareImplicitAllocationFunctions(unit, op);
    collect(qualifiedLookup(unit->globalScope(), name));
  }

  if (candidates.empty()) return nullptr;

  auto keepIf = [&](auto&& predicate) {
    decltype(candidates) kept;
    for (auto& candidate : candidates)
      if (predicate(candidate.second)) kept.push_back(candidate);
    if (!kept.empty()) candidates = std::move(kept);
    return !kept.empty();
  };

  (void)keepIf([](const DeallocationSignature& s) { return s.isDestroying; });

  const auto overAligned =
      unit->typeTraits().has_new_extended_alignment(objectType);
  (void)keepIf([&](const DeallocationSignature& s) {
    return s.hasAlignment == overAligned;
  });

  if (candidates.size() == 1) return candidates.front().first;

  if (inClassScope) {
    for (auto& [fn, signature] : candidates)
      if (!signature.hasSize) return fn;
    return nullptr;
  }

  auto traits = unit->typeTraits();
  auto selectSized =
      traits.is_complete(objectType) &&
      (!isArrayDelete || !traits.has_trivial_destructor(objectType));

  for (auto& [fn, signature] : candidates)
    if (signature.hasSize == selectSized) return fn;

  return candidates.front().first;
}

namespace {

[[nodiscard]] auto isAvailableIn(TranslationUnit* unit,
                                 const BuiltinSignature& signature) -> bool {
  if (!contains(signature.flags, BuiltinFlags::kCplusplus)) return true;
  return unit->language() == LanguageKind::kCXX;
}

[[nodiscard]] auto hasParameterTypes(FunctionSymbol* function,
                                     const FunctionType* type) -> bool {
  auto functionType = type_cast<FunctionType>(function->type());
  if (!functionType) return false;
  return std::ranges::equal(functionType->parameterTypes(),
                            type->parameterTypes());
}

[[nodiscard]] auto findGlobalFunction(TranslationUnit* unit, const Name* name,
                                      const FunctionType* type)
    -> FunctionSymbol* {
  for (auto function :
       views::each_function(qualifiedLookup(unit->globalScope(), name))) {
    if (hasParameterTypes(function, type)) return function;
  }
  return nullptr;
}

auto declareBuiltinOverload(TranslationUnit* unit, const Name* name,
                            const FunctionType* type, BuiltinFlags flags)
    -> FunctionSymbol* {
  auto globalScope = unit->globalScope();
  auto fn = unit->control()->newFunctionSymbol(globalScope, {});
  fn->setName(name);
  fn->setType(type);
  fn->setConstexpr(contains(flags, BuiltinFlags::kConstexpr));
  fn->setNoReturn(contains(flags, BuiltinFlags::kNoReturn));
  fn->setExceptionSpecifier(contains(flags, BuiltinFlags::kNoexcept));
  if (unit->language() == LanguageKind::kCXX)
    fn->setConsteval(contains(flags, BuiltinFlags::kConsteval));
  declareGlobalFunction(unit, globalScope, name, fn);
  return fn;
}

}  // namespace

void declareImplicitAllocationFunctions(TranslationUnit* unit, TokenKind op) {
  auto signature = implicitDeclarationSignatureOf(op);
  if (!isAvailableIn(unit, signature)) return;

  auto name = unit->control()->getOperatorId(op);

  for (std::size_t index = 0; index < signature.count; ++index) {
    auto overload = decodeBuiltinSignature(unit->control(), signature, index);
    if (overload.status != BuiltinOverloadStatus::kOk) continue;
    if (findGlobalFunction(unit, name, overload.type)) continue;
    auto fn =
        declareBuiltinOverload(unit, name, overload.type, signature.flags);
    fn->setLanguageLinkage(LanguageKind::kCXX);
  }
}

auto resolveBuiltinLibcallOperator(TranslationUnit* unit, TokenKind op,
                                   const FunctionType* type)
    -> FunctionSymbol* {
  declareImplicitAllocationFunctions(unit, op);
  return findGlobalFunction(unit, unit->control()->getOperatorId(op), type);
}

auto resolveBuiltinLibcallSymbol(TranslationUnit* unit, const char* nameStr,
                                 const FunctionType* funcType)
    -> FunctionSymbol* {
  auto control = unit->control();
  auto name = control->getIdentifier(nameStr);
  auto globalScope = unit->globalScope();

  auto matches = [&](FunctionSymbol* fn) {
    return fn->hasCLinkage() && fn->type() == funcType;
  };

  if (auto fn = views::find_function(globalScope->find(name), matches))
    return fn;

  auto fn = control->newFunctionSymbol(globalScope, {});
  fn->setName(name);
  fn->setType(funcType);
  fn->setLanguageLinkage(LanguageKind::kC);
  return fn;
}

namespace {

[[nodiscard]] auto declaredBuiltinOverloads(TranslationUnit* unit,
                                            const Identifier* name,
                                            BuiltinFunctionKind kind)
    -> std::vector<FunctionSymbol*> {
  std::vector<FunctionSymbol*> overloads;
  for (auto symbol : unit->globalScope()->find(name)) {
    for (auto function : views::each_function(symbol)) {
      if (function->builtinKind() == kind) overloads.push_back(function);
    }
  }
  return overloads;
}

void declareAvailableBuiltinOverloads(
    TranslationUnit* unit, const Identifier* name, BuiltinFunctionKind kind,
    const BuiltinSignature& signature,
    const std::vector<FunctionSymbol*>& declared,
    const Type* bitIntType = nullptr) {
  for (std::size_t index = 0; index < signature.count; ++index) {
    auto overload =
        decodeBuiltinSignature(unit->control(), signature, index, bitIntType);
    if (overload.status != BuiltinOverloadStatus::kOk) continue;
    auto isDeclared = [&](FunctionSymbol* function) {
      return hasParameterTypes(function, overload.type);
    };
    if (std::ranges::any_of(declared, isDeclared)) continue;
    auto fn =
        declareBuiltinOverload(unit, name, overload.type, signature.flags);
    fn->setBuiltinKind(kind);
  }
}

}  // namespace

void declareBuiltinBitIntOverloads(TranslationUnit* unit,
                                   BuiltinFunctionKind kind,
                                   std::span<const Type* const> argumentTypes) {
  auto signature = builtinSignatureOf(kind);
  if (!contains(signature.flags, BuiltinFlags::kBitIntFamily)) return;
  if (!isAvailableIn(unit, signature)) return;

  auto name = unit->control()->getIdentifier(Token::spell(kind));
  for (auto argumentType : argumentTypes) {
    auto bitIntType = unqualified_cast<UnsignedBitIntType>(argumentType);
    if (!bitIntType) continue;
    auto declared = declaredBuiltinOverloads(unit, name, kind);
    declareAvailableBuiltinOverloads(unit, name, kind, signature, declared,
                                     bitIntType);
  }
}

auto namesBuiltinFunction(Symbol* symbol, BuiltinFunctionKind kind) -> bool {
  return std::ranges::any_of(views::each_function(symbol),
                             [kind](FunctionSymbol* function) {
                               return function->builtinKind() == kind;
                             });
}

auto resolveBuiltinFunctionSymbol(TranslationUnit* unit, const Identifier* name,
                                  BuiltinFunctionKind kind) -> Symbol* {
  if (kind == BuiltinFunctionKind::T_NONE) return nullptr;

  auto signature = builtinSignatureOf(kind);
  if (!signature.count) return nullptr;
  if (!isAvailableIn(unit, signature)) return nullptr;

  auto declared = declaredBuiltinOverloads(unit, name, kind);
  if (declared.size() < signature.count)
    declareAvailableBuiltinOverloads(unit, name, kind, signature, declared);

  for (auto symbol : unit->globalScope()->find(name)) {
    if (!namesBuiltinFunction(symbol, kind)) continue;
    if (auto function = designatedFunction(symbol)) return function;
    return symbol;
  }
  return nullptr;
}

namespace {

[[nodiscard]] auto templateOfInjectedClassName(Symbol* symbol) -> Symbol* {
  auto injected = symbol_cast<InjectedClassNameSymbol>(symbol);
  if (!injected || !injected->classSymbol()) return nullptr;
  return injected->classSymbol()->resolvedDefinition()->primaryTemplateSymbol();
}

class ClassMemberLookupSearch {
 public:
  ClassMemberLookupSearch(const Name* name,
                          const std::function<bool(Symbol*)>& accept)
      : name_(name), accept_(accept) {}

  [[nodiscard]] auto lookup(ClassSymbol* scope) -> ClassMemberLookup {
    auto lookupSet = lookupSetOf(addSubobject(scope));
    return {lookupSet.declaration, lookupSet.ambiguous,
            lookupSet.injectedClassTemplate};
  }

 private:
  struct LookupSet {
    Symbol* declaration = nullptr;
    std::vector<int> subobjects;
    bool ambiguous = false;
    Symbol* injectedClassTemplate = nullptr;
  };

  struct Subobject {
    ClassSymbol* type = nullptr;
    std::vector<int> bases;
    bool hasBaseSubobjects = false;
    std::optional<LookupSet> lookupSet;
  };

  struct Frame {
    int subobject = 0;
    bool entersDerivationPath = false;
    std::size_t nextBase = 0;
    LookupSet lookupSet;
  };

  using DerivationPath = InlinePointerSet<ClassSymbol*, 16>;

  [[nodiscard]] auto addSubobject(ClassSymbol* type) -> int {
    subobjects_.push_back({.type = type->resolvedDefinition()});
    return static_cast<int>(subobjects_.size() - 1);
  }

  [[nodiscard]] auto baseSubobject(BaseClassSymbol* base)
      -> std::optional<int> {
    auto baseClass = symbol_cast<ClassSymbol>(base->symbol());
    if (!baseClass || isDependent(nullptr, baseClass->type()))
      return std::nullopt;
    baseClass = baseClass->resolvedDefinition();
    if (!base->isVirtual()) return addSubobject(baseClass);

    auto [shared, isNew] = virtualBases_.try_emplace(baseClass);
    if (isNew) shared->second = addSubobject(baseClass);
    return shared->second;
  }

  void addBaseSubobjects(int index, const DerivationPath& path) {
    if (subobjects_[index].hasBaseSubobjects) return;
    subobjects_[index].hasBaseSubobjects = true;

    auto type = subobjects_[index].type;
    if (path.contains(type)) return;

    for (auto base : type->baseClasses()) {
      if (auto baseIndex = baseSubobject(base))
        subobjects_[index].bases.push_back(*baseIndex);
    }
  }

  void pushFrame(std::vector<Frame>& frames, DerivationPath& path, int index) {
    addBaseSubobjects(index, path);
    frames.push_back(
        {.subobject = index,
         .entersDerivationPath = path.insert(subobjects_[index].type)});
  }

  [[nodiscard]] auto popFrame(std::vector<Frame>& frames, DerivationPath& path)
      -> LookupSet {
    auto frame = std::move(frames.back());
    frames.pop_back();
    if (frame.entersDerivationPath)
      path.erase(subobjects_[frame.subobject].type);
    return std::move(frame.lookupSet);
  }

  [[nodiscard]] auto nextBaseOf(Frame& frame) const -> std::optional<int> {
    const auto& bases = subobjects_[frame.subobject].bases;
    if (frame.nextBase == bases.size()) return std::nullopt;
    return bases[frame.nextBase++];
  }

  [[nodiscard]] auto declaredLookupSet(int index) const
      -> std::optional<LookupSet> {
    VisitedScopes visited;
    auto declaration = detail::searchScope(subobjects_[index].type, name_,
                                           visited, accept_, false, false);
    if (!declaration) return std::nullopt;
    return LookupSet{
        .declaration = declaration,
        .subobjects = {index},
        .injectedClassTemplate = templateOfInjectedClassName(declaration)};
  }

  [[nodiscard]] auto entersBaseSubobjects(int index, std::vector<Frame>& frames,
                                          DerivationPath& path) -> bool {
    if (subobjects_[index].lookupSet) return false;
    subobjects_[index].lookupSet = declaredLookupSet(index);
    if (subobjects_[index].lookupSet) return false;
    pushFrame(frames, path, index);
    return true;
  }

  [[nodiscard]] auto lookupSetOf(int root) -> LookupSet {
    std::vector<Frame> frames;
    DerivationPath path;
    if (!entersBaseSubobjects(root, frames, path))
      return *subobjects_[root].lookupSet;

    for (;;) {
      auto base = nextBaseOf(frames.back());
      if (!base) {
        const auto subobject = frames.back().subobject;
        auto lookupSet = popFrame(frames, path);
        subobjects_[subobject].lookupSet = lookupSet;
        if (frames.empty()) return lookupSet;
        merge(frames.back().lookupSet, lookupSet);
        continue;
      }

      if (entersBaseSubobjects(*base, frames, path)) continue;
      const auto incoming = *subobjects_[*base].lookupSet;
      merge(frames.back().lookupSet, incoming);
    }
  }

  [[nodiscard]] auto isBaseSubobject(int base, int derived) -> bool {
    if (base == derived) return true;

    std::vector<Frame> frames;
    DerivationPath path;
    std::unordered_set<int> visited{derived};
    pushFrame(frames, path, derived);

    while (!frames.empty()) {
      auto next = nextBaseOf(frames.back());
      if (!next) {
        (void)popFrame(frames, path);
        continue;
      }
      if (*next == base) return true;
      if (visited.insert(*next).second) pushFrame(frames, path, *next);
    }

    return false;
  }

  [[nodiscard]] auto areBaseSubobjects(const std::vector<int>& bases,
                                       const std::vector<int>& derived)
      -> bool {
    return std::ranges::all_of(bases, [&](int base) {
      return std::ranges::any_of(derived, [&](int candidate) {
        return isBaseSubobject(base, candidate);
      });
    });
  }

  [[nodiscard]] static auto declareSameEntities(Symbol* first, Symbol* second)
      -> bool {
    if (first == second) return true;
    if (is_type(first) && is_type(second))
      return first->type() == second->type();

    std::vector<FunctionSymbol*> left;
    std::vector<FunctionSymbol*> right;
    for (auto function : views::each_function(first))
      left.push_back(function->canonical());
    for (auto function : views::each_function(second))
      right.push_back(function->canonical());
    if (left.empty() || right.empty()) return false;
    return std::ranges::is_permutation(left, right);
  }

  [[nodiscard]] auto hasSameSubobjectTypes(const std::vector<int>& first,
                                           const std::vector<int>& second) const
      -> bool {
    if (first.empty() || second.empty()) return true;
    auto target = subobjects_[first.front()].type;
    auto matches = [&](int index) { return subobjects_[index].type == target; };
    return std::ranges::all_of(first, matches) &&
           std::ranges::all_of(second, matches);
  }

  void merge(LookupSet& lookupSet, const LookupSet& incoming) {
    if (!incoming.declaration) return;
    if (!lookupSet.declaration) {
      lookupSet = incoming;
      return;
    }

    if (areBaseSubobjects(incoming.subobjects, lookupSet.subobjects)) return;
    if (areBaseSubobjects(lookupSet.subobjects, incoming.subobjects)) {
      lookupSet = incoming;
      return;
    }

    const auto nonStaticDifferentTypes =
        (is_non_static_member(lookupSet.declaration) ||
         is_non_static_member(incoming.declaration)) &&
        !hasSameSubobjectTypes(lookupSet.subobjects, incoming.subobjects);

    lookupSet.ambiguous =
        lookupSet.ambiguous || incoming.ambiguous || nonStaticDifferentTypes ||
        !declareSameEntities(lookupSet.declaration, incoming.declaration);
    if (lookupSet.injectedClassTemplate != incoming.injectedClassTemplate)
      lookupSet.injectedClassTemplate = nullptr;
    for (auto subobject : incoming.subobjects) {
      if (!std::ranges::contains(lookupSet.subobjects, subobject))
        lookupSet.subobjects.push_back(subobject);
    }
  }

  const Name* name_;
  const std::function<bool(Symbol*)>& accept_;
  std::vector<Subobject> subobjects_;
  std::unordered_map<ClassSymbol*, int> virtualBases_;
};

}  // namespace

auto lookupClassMember(ClassSymbol* scope, const Name* name,
                       const std::function<bool(Symbol*)>& accept)
    -> ClassMemberLookup {
  if (!scope || !name) return {};
  scope = scope->resolvedDefinition();
  if (!scope) return {};
  VisitedScopes visited;
  if (auto symbol =
          detail::searchScope(scope, name, visited, accept, false, false))
    return {symbol, false};
  if (scope->baseClasses().empty()) return {};

  return ClassMemberLookupSearch{name, accept}.lookup(scope);
}

}  // namespace cxx
