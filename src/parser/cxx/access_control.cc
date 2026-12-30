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

#include <cxx/access_control.h>
#include <cxx/control.h>
#include <cxx/dependent_types.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <algorithm>
#include <format>
#include <memory_resource>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace cxx {

namespace {

struct DeclaredMember {
  ClassSymbol* declaringClass = nullptr;
  AccessSpecifier accessSpecifier = AccessSpecifier::kPublic;
};

enum class Derivation {
  kUnrelated,
  kDerived,
  kDependent,
};

[[nodiscard]] auto normalize(ClassSymbol* classSymbol) -> ClassSymbol* {
  if (!classSymbol) return nullptr;
  return classSymbol->resolvedDefinition();
}

[[nodiscard]] auto innermostClassOf(ScopeSymbol* scope) -> ClassSymbol* {
  if (auto classSymbol = symbol_cast<ClassSymbol>(scope)) return classSymbol;
  return scope->enclosingClass();
}

[[nodiscard]] auto instantiationParentOf(ClassSymbol* symbol) -> ClassSymbol* {
  if (auto primary = symbol->primaryTemplateSymbol())
    return primary->canonical();
  auto pattern = symbol_cast<ClassSymbol>(symbol->instantiationPattern());
  if (!pattern) {
    pattern = symbol_cast<ClassSymbol>(
        symbol->resolvedDefinition()->instantiationPattern());
  }
  return pattern ? pattern->canonical() : nullptr;
}

[[nodiscard]] auto instantiationParentOf(FunctionSymbol* symbol)
    -> FunctionSymbol* {
  if (auto primary = symbol->primaryTemplateSymbol())
    return primary->canonical();
  auto pattern = symbol_cast<FunctionSymbol>(symbol->instantiationPattern());
  return pattern ? pattern->canonical() : nullptr;
}

template <typename SymbolT>
[[nodiscard]] auto isDerivedFromPattern(SymbolT* target, SymbolT* pattern)
    -> bool {
  auto targetPattern = pattern->canonical();
  auto current = target->canonical();
  while (current) {
    if (current == targetPattern) return true;
    auto next = instantiationParentOf(current);
    if (!next || next == current) break;
    current = next;
  }
  return false;
}

[[nodiscard]] auto canInstantiateTo(TranslationUnit* unit, ClassSymbol* pattern,
                                    ClassSymbol* target) -> bool {
  if (!pattern || !target) return false;
  if (!isDependent(unit, pattern->type())) return false;
  auto effectivePattern = pattern->primaryTemplateSymbol()
                              ? pattern->primaryTemplateSymbol()
                              : pattern;
  return isDerivedFromPattern(target, effectivePattern);
}

[[nodiscard]] auto canInstantiateTo(TranslationUnit* unit,
                                    FunctionSymbol* pattern,
                                    FunctionSymbol* target) -> bool {
  if (!pattern || !target) return false;
  if (!isEnclosedInDependentTemplate(unit, pattern, true)) return false;
  return isDerivedFromPattern(target, pattern);
}

[[nodiscard]] auto matchesQualifier(ScopeSymbol* parent, ClassSymbol* qualifier)
    -> bool {
  auto parentClass = symbol_cast<ClassSymbol>(parent);
  if (!parentClass || !qualifier) return false;
  auto canonicalParent = parentClass->canonical();
  qualifier = qualifier->canonical();
  if (canonicalParent == qualifier) return true;
  if (isDerivedFromPattern(canonicalParent, qualifier)) return true;
  auto qualifierParent = symbol_cast<ClassSymbol>(qualifier->parent());
  if (!qualifierParent || canonicalParent->name() != qualifier->name())
    return false;
  return matchesQualifier(canonicalParent->parent(), qualifierParent);
}

[[nodiscard]] auto derivationOf(TranslationUnit* unit, ClassSymbol* derived,
                                ClassSymbol* base) -> Derivation {
  derived = normalize(derived);
  base = normalize(base);
  if (!derived || !base) return Derivation::kUnrelated;
  if (derived == base) return Derivation::kDerived;

  auto derivation = Derivation::kUnrelated;
  auto scratch = unit->control()->scratchMemory();
  std::pmr::vector<ClassSymbol*> queue{{derived}, scratch};
  std::pmr::unordered_set<ClassSymbol*> visited{{derived}, scratch};

  for (std::size_t index = 0; index < queue.size(); ++index) {
    auto current = queue[index];

    if (canInstantiateTo(unit, current, base))
      derivation = Derivation::kDependent;

    for (auto baseClass : current->baseClasses()) {
      if (isDependentBaseClass(unit, current, baseClass))
        derivation = Derivation::kDependent;

      auto candidate = resolved_base_class(baseClass);
      if (candidate == base) return Derivation::kDerived;
      if (!candidate) continue;
      if (!visited.insert(candidate).second) continue;
      queue.push_back(candidate);
    }
  }

  return derivation;
}

[[nodiscard]] auto isFriendDeclaration(Symbol* symbol) -> bool {
  if (auto function = symbol_cast<FunctionSymbol>(symbol))
    return function->isFriend();
  if (auto classSymbol = symbol_cast<ClassSymbol>(symbol))
    return classSymbol->isFriend();
  return false;
}

[[nodiscard]] auto declaredFunctionOf(FunctionSymbol* function)
    -> FunctionSymbol* {
  if (auto primary = symbol_cast<FunctionSymbol>(primary_template_of(function)))
    function = primary;
  return function->canonical();
}

[[nodiscard]] auto introduces(UsingDeclarationSymbol* usingDeclaration,
                              Symbol* member) -> bool {
  if (auto function = symbol_cast<FunctionSymbol>(member)) {
    for (auto introduced : usingDeclaration->introducedFunctions()) {
      if (declaredFunctionOf(introduced) == declaredFunctionOf(function))
        return true;
    }
    return false;
  }

  auto target = usingDeclaration->target();
  if (!target) return false;
  if (auto primary = primary_template_of(member)) member = primary;
  return target->canonical() == member->canonical();
}

[[nodiscard]] auto usingDeclarationIntroducing(Symbol* member,
                                               ClassSymbol* classSymbol)
    -> UsingDeclarationSymbol* {
  if (!member || !member->name()) return nullptr;
  if (symbol_cast<UsingDeclarationSymbol>(member)) return nullptr;

  for (auto candidate : classSymbol->find(member->name())) {
    if (auto usingDeclaration =
            symbol_cast<UsingDeclarationSymbol>(candidate)) {
      if (introduces(usingDeclaration, member)) return usingDeclaration;
      continue;
    }

    auto overloadSet = symbol_cast<OverloadSetSymbol>(candidate);
    if (!overloadSet) continue;

    for (auto usingDeclaration : overloadSet->usingDeclarations()) {
      if (introduces(usingDeclaration, member)) return usingDeclaration;
    }
  }

  return nullptr;
}

[[nodiscard]] auto injectsMembersIntoEnclosingClass(ClassSymbol* classSymbol)
    -> bool {
  if (classSymbol->name()) return false;

  auto enclosingClass = symbol_cast<ClassSymbol>(classSymbol->parent());
  if (!enclosingClass) return false;

  auto target = normalize(classSymbol);
  for (auto field : views::members(enclosingClass) | views::non_static_fields) {
    if (normalize(anonymous_member_class(field)) == target) return true;
  }

  return false;
}

[[nodiscard]] auto isInjectedIntoEnclosingClass(Symbol* member,
                                                ClassSymbol* classSymbol)
    -> bool {
  if (!injectsMembersIntoEnclosingClass(classSymbol)) return false;
  auto field = symbol_cast<FieldSymbol>(member);
  return field && !field->isStatic();
}

[[nodiscard]] auto declaredMemberOf(Symbol* member) -> DeclaredMember {
  if (!member) return {};
  if (isFriendDeclaration(member)) return {};

  if (auto function = symbol_cast<FunctionSymbol>(member)) {
    if (auto inherited = function->inheritedConstructorOrigin())
      return declaredMemberOf(inherited);
  }

  auto access = member->accessSpecifier();

  for (auto declaringScope = member->parent(); declaringScope;
       declaringScope = declaringScope->parent()) {
    if (auto classSymbol = symbol_cast<ClassSymbol>(declaringScope)) {
      if (!isInjectedIntoEnclosingClass(member, classSymbol))
        return {normalize(classSymbol), access};
      access = std::max(access, classSymbol->accessSpecifier());
      continue;
    }

    if (!declaringScope->isEnum() && !declaringScope->isScopedEnum()) break;

    access = std::max(access, declaringScope->accessSpecifier());
  }

  return {};
}

[[nodiscard]] auto inheritedAccess(std::optional<AccessSpecifier> accessInBase,
                                   AccessSpecifier baseAccess)
    -> std::optional<AccessSpecifier> {
  if (!accessInBase) return std::nullopt;
  if (*accessInBase == AccessSpecifier::kPrivate) return std::nullopt;
  return std::max(*accessInBase, baseAccess);
}

class SubobjectHierarchy {
 public:
  struct BaseEdge {
    int subobject = 0;
    AccessSpecifier access = AccessSpecifier::kPublic;
  };

  struct Node {
    ClassSymbol* type = nullptr;
    std::pmr::vector<BaseEdge> bases;
    std::optional<AccessSpecifier> directAccess;
    bool isDominated = false;

    Node(ClassSymbol* type, std::pmr::memory_resource* scratchMemory)
        : type(type), bases(scratchMemory) {}
  };

  SubobjectHierarchy(std::pmr::memory_resource* scratchMemory,
                     ClassSymbol* root, Symbol* member, DeclaredMember declared,
                     bool ignoreUsingDeclarations)
      : scratchMemory_(scratchMemory),
        member_(member),
        declared_(declared),
        ignoreUsingDeclarations_(ignoreUsingDeclarations),
        nodes_(scratchMemory),
        postOrder_(scratchMemory),
        declNodes_(scratchMemory) {
    build(root);
    markDominatedDeclarations();
  }

  [[nodiscard]] auto node(int index) const -> const Node& {
    return nodes_[index];
  }

  [[nodiscard]] auto postOrder() const -> std::span<const int> {
    return postOrder_;
  }

  [[nodiscard]] auto size() const -> std::size_t { return nodes_.size(); }

 private:
  struct Frame {
    int index = 0;
    std::size_t nextBase = 0;
    bool enteredPath = false;
  };

  [[nodiscard]] auto addNode(ClassSymbol* type) -> int {
    const auto index = static_cast<int>(nodes_.size());
    nodes_.emplace_back(type, scratchMemory_);
    if (type == declared_.declaringClass) {
      nodes_[index].directAccess = declared_.accessSpecifier;
      declNodes_.push_back(index);
    } else if (!ignoreUsingDeclarations_ && member_) {
      if (auto usingDecl = usingDeclarationIntroducing(member_, type)) {
        nodes_[index].directAccess = usingDecl->accessSpecifier();
        declNodes_.push_back(index);
      }
    }
    return index;
  }

  void build(ClassSymbol* root) {
    std::pmr::unordered_map<ClassSymbol*, int> virtualBases{scratchMemory_};
    std::pmr::unordered_set<ClassSymbol*> path{scratchMemory_};
    std::pmr::vector<Frame> frames{scratchMemory_};

    auto push = [&](int index) {
      auto type = nodes_[index].type;
      if (type == declared_.declaringClass || !path.insert(type).second) {
        postOrder_.push_back(index);
        return;
      }
      frames.push_back({index, 0, true});
    };

    push(addNode(root));

    while (!frames.empty()) {
      auto& frame = frames.back();
      auto type = nodes_[frame.index].type;
      const auto& baseClasses = type->baseClasses();

      if (frame.nextBase >= baseClasses.size()) {
        if (frame.enteredPath) path.erase(type);
        postOrder_.push_back(frame.index);
        frames.pop_back();
        continue;
      }

      auto baseClass = baseClasses[frame.nextBase++];
      auto base = resolved_base_class(baseClass);
      if (!base) continue;

      if (baseClass->isVirtual()) {
        if (auto it = virtualBases.find(base); it != virtualBases.end()) {
          nodes_[frame.index].bases.push_back(
              {it->second, baseClass->accessSpecifier()});
          continue;
        }
        const auto baseIndex = addNode(base);
        virtualBases.emplace(base, baseIndex);
        nodes_[frame.index].bases.push_back(
            {baseIndex, baseClass->accessSpecifier()});
        push(baseIndex);
        continue;
      }

      const auto baseIndex = addNode(base);
      nodes_[frame.index].bases.push_back(
          {baseIndex, baseClass->accessSpecifier()});
      push(baseIndex);
    }
  }

  void markDominatedDeclarations() {
    if (declNodes_.size() <= 1) return;

    std::pmr::vector<bool> visited(nodes_.size(), false, scratchMemory_);
    std::pmr::vector<int> queue{scratchMemory_};

    for (auto declIndex : declNodes_) {
      for (const auto& edge : nodes_[declIndex].bases) {
        if (!visited[edge.subobject]) {
          visited[edge.subobject] = true;
          queue.push_back(edge.subobject);
        }
      }
    }

    for (std::size_t i = 0; i < queue.size(); ++i) {
      const auto current = queue[i];
      if (nodes_[current].directAccess) nodes_[current].isDominated = true;
      for (const auto& edge : nodes_[current].bases) {
        if (!visited[edge.subobject]) {
          visited[edge.subobject] = true;
          queue.push_back(edge.subobject);
        }
      }
    }
  }

  std::pmr::memory_resource* scratchMemory_;
  Symbol* member_;
  DeclaredMember declared_;
  bool ignoreUsingDeclarations_;
  std::pmr::vector<Node> nodes_;
  std::pmr::vector<int> postOrder_;
  std::pmr::vector<int> declNodes_;
};

class EffectiveAccess {
 public:
  EffectiveAccess(std::pmr::memory_resource* scratchMemory,
                  const SubobjectHierarchy& hierarchy)
      : access_(hierarchy.size(), std::nullopt, scratchMemory) {
    for (int index : hierarchy.postOrder()) {
      const auto& current = hierarchy.node(index);
      if (current.directAccess) {
        access_[index] =
            current.isDominated ? std::nullopt : current.directAccess;
        continue;
      }

      std::optional<AccessSpecifier> best;
      for (const auto& edge : current.bases) {
        auto inherited = inheritedAccess(access_[edge.subobject], edge.access);
        if (!inherited) continue;
        if (best && *best <= *inherited) continue;
        best = inherited;
      }
      access_[index] = best;
    }
  }

  [[nodiscard]] auto asSubobject(int index) const
      -> std::optional<AccessSpecifier> {
    return access_[index];
  }

 private:
  std::pmr::vector<std::optional<AccessSpecifier>> access_;
};

[[nodiscard]] auto deniedMemberOf(std::pmr::memory_resource* scratchMemory,
                                  Symbol* member, ClassSymbol* designatingClass)
    -> DeclaredMember {
  auto declared = declaredMemberOf(member);
  designatingClass = normalize(designatingClass);
  if (!designatingClass) return declared;

  SubobjectHierarchy hierarchy{scratchMemory, designatingClass, member,
                               declared, false};
  EffectiveAccess effectiveAccess{scratchMemory, hierarchy};
  auto access =
      effectiveAccess.asSubobject(0).value_or(AccessSpecifier::kPrivate);

  std::pmr::vector<bool> visited(hierarchy.size(), false, scratchMemory);
  std::pmr::vector<int> queue(1, 0, scratchMemory);
  visited[0] = true;

  for (std::size_t i = 0; i < queue.size(); ++i) {
    const auto& current = hierarchy.node(queue[i]);
    if (current.directAccess) {
      if (!current.isDominated && current.type != declared.declaringClass &&
          *current.directAccess == access) {
        return {current.type, access};
      }
      continue;
    }

    for (const auto& edge : current.bases) {
      if (!visited[edge.subobject]) {
        visited[edge.subobject] = true;
        queue.push_back(edge.subobject);
      }
    }
  }

  return {declared.declaringClass, access};
}

[[nodiscard]] auto accessKindOf(AccessSpecifier access) -> std::string_view {
  if (access == AccessSpecifier::kProtected) return "protected";
  return "private";
}

[[nodiscard]] auto checkMember(TranslationUnit* unit,
                               const AccessContext& accessContext,
                               Symbol* member, ClassSymbol* designatingClass,
                               ClassSymbol* objectClass, SourceLocation loc)
    -> bool {
  if (accessContext.isAccessible(member, designatingClass, objectClass))
    return true;

  auto denied = deniedMemberOf(unit->control()->scratchMemory(), member,
                               designatingClass);
  if (!denied.declaringClass) return true;

  unit->error(loc, std::format("'{}' is a {} member of '{}'",
                               to_diag_string(member->name()),
                               accessKindOf(denied.accessSpecifier),
                               to_diag_string(denied.declaringClass->type())));

  return false;
}

}  // namespace

class AccessContext::FriendMatcher {
 public:
  explicit FriendMatcher(const AccessContext& context) : context_(context) {}

  [[nodiscard]] static auto eitherOf(Result lhs, Result rhs) -> Result {
    if (lhs == Result::kAccessible) return lhs;
    if (rhs == Result::kAccessible) return rhs;
    if (lhs == Result::kDependent) return lhs;
    return rhs;
  }

  [[nodiscard]] static auto bothOf(Result lhs, Result rhs) -> Result {
    if (lhs == Result::kInaccessible) return lhs;
    if (rhs == Result::kInaccessible) return rhs;
    if (lhs == Result::kDependent) return lhs;
    return rhs;
  }

  [[nodiscard]] static auto accessGrantedBy(Derivation derivation) -> Result {
    switch (derivation) {
      case Derivation::kDerived:
        return Result::kAccessible;
      case Derivation::kDependent:
        return Result::kDependent;
      case Derivation::kUnrelated:
        return Result::kInaccessible;
    }
    return Result::kInaccessible;
  }

  [[nodiscard]] auto isMemberOf(ClassSymbol* classSymbol) const -> bool {
    context_.materialize();
    return std::ranges::contains(context_.memberClasses_,
                                 normalize(classSymbol));
  }

  [[nodiscard]] auto friendshipOf(ClassSymbol* classSymbol) const -> Result {
    if (!classSymbol) return Result::kInaccessible;
    context_.materialize();

    auto result = Result::kInaccessible;
    for (const auto& entry : classSymbol->canonical()->friends()) {
      result = eitherOf(result, matches(entry));
      if (result == Result::kAccessible) return result;
    }
    return result;
  }

 private:
  [[nodiscard]] auto matches(const Friend& entry) const -> Result {
    switch (entry.kind) {
      case FriendKind::kEntity:
        if (auto friendClass = symbol_cast<ClassSymbol>(entry.symbol))
          return matchesEntity(
              friendClass, context_.memberClasses_,
              !friendClass->canonical()->isSpecialization() &&
                  friendClass->canonical()->isTemplatePattern());
        if (auto friendFunction = symbol_cast<FunctionSymbol>(entry.symbol))
          return matchesEntity(
              friendFunction, context_.enclosingFunctions_,
              context_.unit_->typeTraits().is_function_template(
                  friendFunction->canonical()));
        return Result::kInaccessible;
      case FriendKind::kFunctionTemplateSpecialization:
        return matchesFunctionSpecialization(
            symbol_cast<FunctionSymbol>(entry.symbol), entry.templateArguments);
      case FriendKind::kDependentMemberClass:
        return matchesDependentMember(symbol_cast<ClassSymbol>(entry.symbol),
                                      entry.memberName,
                                      context_.memberClasses_);
      case FriendKind::kDependentMemberFunction:
        return matchesDependentMember(symbol_cast<ClassSymbol>(entry.symbol),
                                      entry.memberName,
                                      context_.enclosingFunctions_);
    }
    return Result::kInaccessible;
  }

  template <typename SymbolT>
  [[nodiscard]] auto matchesEntity(SymbolT* friendSymbol,
                                   const std::vector<SymbolT*>& contexts,
                                   bool isTemplate) const -> Result {
    if (!friendSymbol) return Result::kInaccessible;
    friendSymbol = friendSymbol->canonical();

    auto result = Result::kInaccessible;
    for (auto ctx : contexts) {
      auto canonicalCtx = ctx->canonical();
      if (canonicalCtx == friendSymbol) return Result::kAccessible;
      if (isTemplate) {
        auto primary = canonicalCtx->primaryTemplateSymbol();
        if (primary && primary->canonical() == friendSymbol)
          return Result::kAccessible;
      }
      if (canInstantiateTo(context_.unit_, ctx, friendSymbol))
        result = Result::kDependent;
    }
    return result;
  }

  [[nodiscard]] auto matchesFunctionSpecialization(
      FunctionSymbol* primary,
      std::span<const TemplateArgument> arguments) const -> Result {
    if (!primary) return Result::kInaccessible;
    primary = primary->canonical();

    auto result = Result::kInaccessible;
    for (auto ctx : context_.enclosingFunctions_) {
      if (ctx->isSpecialization()) {
        auto ctxPrimary = ctx->primaryTemplateSymbol();
        if (ctxPrimary && ctxPrimary->canonical() == primary &&
            compare_args(context_.unit_, arguments, ctx->templateArguments())) {
          return Result::kAccessible;
        }
      }
      if (canInstantiateTo(context_.unit_, ctx, primary))
        result = Result::kDependent;
    }
    return result;
  }

  template <typename SymbolT>
  [[nodiscard]] auto matchesDependentMember(
      ClassSymbol* qualifier, const Name* memberName,
      const std::vector<SymbolT*>& contexts) const -> Result {
    if (!qualifier || !memberName) return Result::kInaccessible;
    qualifier = qualifier->canonical();

    for (auto ctx : contexts) {
      if (ctx->name() != memberName) continue;
      if (matchesQualifier(ctx->canonical()->parent(), qualifier))
        return Result::kAccessible;
    }
    return Result::kInaccessible;
  }

  const AccessContext& context_;
};

class AccessContext::Query {
 public:
  Query(const AccessContext& context, Symbol* member, DeclaredMember declared,
        ClassSymbol* designatingClass, ClassSymbol* objectClass,
        bool ignoreUsingDeclarations = false)
      : context_(context),
        friends_(context),
        hierarchy_(context.unit_->control()->scratchMemory(), designatingClass,
                   member, declared, ignoreUsingDeclarations),
        effectiveAccess_(context.unit_->control()->scratchMemory(), hierarchy_),
        member_(member),
        declaringClass_(declared.declaringClass),
        objectClass_(normalize(objectClass)),
        accessible_(hierarchy_.size(), Result::kInaccessible,
                    context.unit_->control()->scratchMemory()) {}

  [[nodiscard]] auto run() -> Result {
    auto result = accessInRoot();
    if (result != Result::kInaccessible) return result;
    if (isUnknownSpecialization(hierarchy_.node(0).type))
      return Result::kDependent;
    return result;
  }

  [[nodiscard]] auto accessInRoot() -> Result {
    restrictsObject_ = restrictsObjectInRoot();

    const auto& root = hierarchy_.node(0);
    if (root.directAccess) {
      if (root.isDominated) return Result::kInaccessible;
      return grants(root.type, *root.directAccess);
    }
    if (auto access = effectiveAccess_.asSubobject(0)) {
      if (grants(root.type, *access) == Result::kAccessible)
        return Result::kAccessible;
    }

    for (int subobject : hierarchy_.postOrder()) {
      const auto& current = hierarchy_.node(subobject);
      auto namingClass = current.type;
      if (current.directAccess) {
        accessible_[subobject] =
            current.isDominated ? Result::kInaccessible
                                : grants(namingClass, *current.directAccess);
        continue;
      }

      auto result = Result::kInaccessible;
      if (auto access = effectiveAccess_.asSubobject(subobject))
        result = grants(namingClass, *access);

      if (result != Result::kAccessible) {
        for (const auto& edge : current.bases) {
          auto base = hierarchy_.node(edge.subobject).type;
          if (isInventedMemberOf(base)) continue;

          auto inBase = accessible_[edge.subobject];
          if (inBase == Result::kInaccessible) continue;

          auto baseAccess =
              edge.access == AccessSpecifier::kPublic
                  ? Result::kAccessible
                  : context_.baseClassAccess(namingClass, base,
                                             restrictedObjectClass());
          result = FriendMatcher::eitherOf(
              result, FriendMatcher::bothOf(baseAccess, inBase));
          if (result == Result::kAccessible) break;
        }
      }

      if (result == Result::kInaccessible &&
          hasDependentBaseClass(context_.unit_, namingClass)) {
        result = Result::kDependent;
      }

      accessible_[subobject] = result;
    }

    return accessible_[0];
  }

  [[nodiscard]] static auto check(const AccessContext& context, Symbol* member,
                                  ClassSymbol* designatingClass,
                                  ClassSymbol* objectClass) -> Result {
    if (!member) return Result::kAccessible;

    if (symbol_cast<OverloadSetSymbol>(member)) {
      auto result = Result::kInaccessible;
      for (auto function : views::each_function(member)) {
        result = FriendMatcher::eitherOf(
            result, check(context, function, designatingClass, objectClass));
        if (result == Result::kAccessible) break;
      }
      return result;
    }

    auto declared = declaredMemberOf(member);
    if (!declared.declaringClass) return Result::kAccessible;

    if (!designatingClass) designatingClass = declared.declaringClass;
    designatingClass = normalize(designatingClass);
    if (!designatingClass) return Result::kAccessible;

    Query query{context, member, declared, designatingClass, objectClass};
    return query.run();
  }

 private:
  [[nodiscard]] auto isUnknownSpecialization(ClassSymbol* namingClass) const
      -> bool {
    auto type = namingClass->type();
    if (isCurrentInstantiation(context_.accessingScope_, type)) return false;
    return isDependent(context_.unit_, type) ||
           isEnclosedInDependentTemplate(context_.unit_, namingClass,
                                         /*stopAtConcreteSpecialization=*/true);
  }

  [[nodiscard]] auto restrictsObjectInRoot() const -> bool {
    if (!objectClass_) return false;
    if (!member_) return true;
    if (!is_non_static_member(member_)) return false;
    auto access = effectiveAccess_.asSubobject(0);
    return access == AccessSpecifier::kProtected;
  }

  [[nodiscard]] auto isInventedMemberOf(ClassSymbol* classSymbol) const
      -> bool {
    if (member_) return false;
    return classSymbol == declaringClass_;
  }

  [[nodiscard]] auto grants(ClassSymbol* namingClass, AccessSpecifier access)
      -> Result {
    if (access == AccessSpecifier::kPublic) return Result::kAccessible;
    if (friends_.isMemberOf(namingClass)) return Result::kAccessible;

    auto result = friends_.friendshipOf(namingClass);
    if (result == Result::kAccessible) return result;

    result = FriendMatcher::eitherOf(result,
                                     membershipAfterInstantiation(namingClass));
    if (access == AccessSpecifier::kPrivate) return result;

    result = FriendMatcher::eitherOf(
        result, grantsThroughDerivedMemberClasses(namingClass));
    if (result == Result::kAccessible) return result;

    if (!restrictsObject_) return result;
    return FriendMatcher::eitherOf(result,
                                   grantsThroughObjectFriends(namingClass));
  }

  [[nodiscard]] auto restrictedObjectClass() const -> ClassSymbol* {
    if (!restrictsObject_) return nullptr;
    return objectClass_;
  }

  [[nodiscard]] auto membershipAfterInstantiation(ClassSymbol* namingClass)
      -> Result {
    for (auto memberClass : context_.memberClasses_) {
      if (canInstantiateTo(context_.unit_, memberClass, namingClass))
        return Result::kDependent;
    }
    return Result::kInaccessible;
  }

  [[nodiscard]] auto grantsThroughDerivedMemberClasses(ClassSymbol* namingClass)
      -> Result {
    auto result = Result::kInaccessible;

    for (auto grantingClass : context_.memberClasses_) {
      auto derivation =
          derivationOf(context_.unit_, grantingClass, namingClass);
      auto granted =
          FriendMatcher::bothOf(FriendMatcher::accessGrantedBy(derivation),
                                satisfiesObjectRestriction(grantingClass));
      result = FriendMatcher::eitherOf(result, granted);
      if (result == Result::kAccessible) break;
    }

    return result;
  }

  [[nodiscard]] auto grantsThroughObjectFriends(ClassSymbol* namingClass)
      -> Result {
    auto result = Result::kInaccessible;
    auto scratch = context_.unit_->control()->scratchMemory();
    std::pmr::vector<ClassSymbol*> queue{{objectClass_}, scratch};
    std::pmr::unordered_set<ClassSymbol*> visited{{objectClass_}, scratch};

    for (std::size_t index = 0; index < queue.size(); ++index) {
      auto candidate = queue[index];

      if (candidate != namingClass) {
        auto derivation = derivationOf(context_.unit_, candidate, namingClass);
        auto granted =
            FriendMatcher::bothOf(FriendMatcher::accessGrantedBy(derivation),
                                  friends_.friendshipOf(candidate));
        result = FriendMatcher::eitherOf(result, granted);
        if (result == Result::kAccessible) return result;
      }

      for (auto baseClass : candidate->baseClasses()) {
        auto base = resolved_base_class(baseClass);
        if (!base) continue;
        if (!visited.insert(base).second) continue;
        queue.push_back(base);
      }
    }

    return result;
  }

  [[nodiscard]] auto satisfiesObjectRestriction(ClassSymbol* grantingClass)
      -> Result {
    if (!restrictsObject_) return Result::kAccessible;
    return FriendMatcher::accessGrantedBy(
        derivationOf(context_.unit_, objectClass_, grantingClass));
  }

  const AccessContext& context_;
  FriendMatcher friends_;
  SubobjectHierarchy hierarchy_;
  EffectiveAccess effectiveAccess_;
  Symbol* member_;
  ClassSymbol* declaringClass_;
  ClassSymbol* objectClass_;
  bool restrictsObject_ = false;
  std::pmr::vector<Result> accessible_;
};

auto declaringClassOf(Symbol* member) -> ClassSymbol* {
  return declaredMemberOf(member).declaringClass;
}

auto implicitObjectClassOf(TranslationUnit* unit, Symbol* member,
                           ScopeSymbol* accessingScope) -> ClassSymbol* {
  auto declaringClass = declaringClassOf(member);
  if (!declaringClass) return nullptr;
  if (!accessingScope) return nullptr;

  for (auto classSymbol = innermostClassOf(accessingScope); classSymbol;
       classSymbol = classSymbol->enclosingClass()) {
    auto derivation = derivationOf(unit, classSymbol, declaringClass);
    if (derivation == Derivation::kDerived) return normalize(classSymbol);
  }

  return nullptr;
}

AccessContext::AccessContext(TranslationUnit* unit, ScopeSymbol* accessingScope)
    : unit_(unit), accessingScope_(accessingScope) {}

void AccessContext::materialize() const {
  if (materialized_) return;
  materialized_ = true;

  for (auto scope = accessingScope_; scope; scope = scope->parent()) {
    if (auto classSymbol = normalize(symbol_cast<ClassSymbol>(scope));
        classSymbol && !std::ranges::contains(memberClasses_, classSymbol))
      memberClasses_.push_back(classSymbol);

    auto function = symbol_cast<FunctionSymbol>(scope);
    if (function &&
        !std::ranges::contains(enclosingFunctions_, function->canonical()))
      enclosingFunctions_.push_back(function->canonical());
  }
}

auto AccessContext::baseClassAccess(ClassSymbol* derived, ClassSymbol* base,
                                    ClassSymbol* objectClass) const -> Result {
  const auto key = BaseClassAccessKey{derived, base, objectClass};
  if (auto it = baseClassAccess_.find(key); it != baseClassAccess_.end())
    return it->second;

  Query query{*this, nullptr, DeclaredMember{base, AccessSpecifier::kPublic},
              derived, objectClass};
  auto result = query.run();
  baseClassAccess_.emplace(key, result);
  return result;
}

auto AccessContext::isAccessible(Symbol* member, ClassSymbol* designatingClass,
                                 ClassSymbol* objectClass) const -> bool {
  return Query::check(*this, member, designatingClass, objectClass) !=
         Result::kInaccessible;
}

auto AccessContext::isAccessibleDeclaration(Symbol* member,
                                            ClassSymbol* designatingClass) const
    -> bool {
  auto declared = declaredMemberOf(member);
  if (!declared.declaringClass) return true;
  if (normalize(designatingClass) == normalize(member->enclosingClass()))
    designatingClass = declared.declaringClass;
  designatingClass = normalize(designatingClass);
  if (!designatingClass) return true;
  Query query{*this, member, declared, designatingClass, nullptr, true};
  return query.run() != Result::kInaccessible;
}

auto AccessContext::isAccessibleBaseClass(ClassSymbol* derived,
                                          ClassSymbol* base) const -> bool {
  derived = normalize(derived);
  base = normalize(base);
  if (!derived || !base) return false;
  if (derived == base) return true;
  return baseClassAccess(derived, base, nullptr) != Result::kInaccessible;
}

auto checkMemberAccess(TranslationUnit* unit, ScopeSymbol* accessingScope,
                       Symbol* member, ClassSymbol* designatingClass,
                       ClassSymbol* objectClass, SourceLocation loc) -> bool {
  if (!unit->config().checkTypes ||
      (unit->suppressAccessChecks() && !unit->isInstantiatingTemplate()))
    return true;
  AccessContext accessContext{unit, accessingScope};
  return checkMember(unit, accessContext, member, designatingClass, objectClass,
                     loc);
}

void checkDeferredAccess(TranslationUnit* unit, ScopeSymbol* accessingScope,
                         std::span<const DeferredAccessCheck> checks) {
  if (!unit->config().checkTypes ||
      (unit->suppressAccessChecks() && !unit->isInstantiatingTemplate()) ||
      checks.empty())
    return;
  AccessContext accessContext{unit, accessingScope};
  for (const auto& check : checks) {
    (void)checkMember(unit, accessContext, check.member, check.designatingClass,
                      check.objectClass, check.loc);
  }
}

}  // namespace cxx
