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
#include <cxx/binder.h>
#include <cxx/codegen/codegen.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/external_name_encoder.h>
#include <cxx/function_body.h>
#include <cxx/initialization.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/views/symbols.h>

#include <filesystem>
#include <format>

namespace cxx {
struct Codegen::DeclarationVisitor {
  Codegen& gen;

  void allocateLocals(ScopeSymbol* block);
  void emitFunctionBody(FunctionBodyAST* body);
  void emitFunctionBody(CompoundStatementAST* body);

  auto operator()(SimpleDeclarationAST* ast) -> DeclarationResult;
  auto operator()(AsmDeclarationAST* ast) -> DeclarationResult;
  auto operator()(NamespaceAliasDefinitionAST* ast) -> DeclarationResult;
  auto operator()(UsingDeclarationAST* ast) -> DeclarationResult;
  auto operator()(UsingEnumDeclarationAST* ast) -> DeclarationResult;
  auto operator()(UsingDirectiveAST* ast) -> DeclarationResult;
  auto operator()(StaticAssertDeclarationAST* ast) -> DeclarationResult;
  auto operator()(ConstevalBlockDeclarationAST* ast) -> DeclarationResult;
  auto operator()(AliasDeclarationAST* ast) -> DeclarationResult;
  auto operator()(OpaqueEnumDeclarationAST* ast) -> DeclarationResult;
  auto operator()(FunctionDefinitionAST* ast) -> DeclarationResult;
  auto emitFunctionDefinition(ScopeSymbol* definition, AST* ast, AST* body,
                              ir::FunctionRef func) -> DeclarationResult;
  auto operator()(TemplateDeclarationAST* ast) -> DeclarationResult;
  auto operator()(ConceptDefinitionAST* ast) -> DeclarationResult;
  auto operator()(DeductionGuideAST* ast) -> DeclarationResult;
  auto operator()(ExplicitInstantiationAST* ast) -> DeclarationResult;
  auto operator()(ExportDeclarationAST* ast) -> DeclarationResult;
  auto operator()(ExportCompoundDeclarationAST* ast) -> DeclarationResult;
  auto operator()(LinkageSpecificationAST* ast) -> DeclarationResult;
  auto operator()(NamespaceDefinitionAST* ast) -> DeclarationResult;
  auto operator()(EmptyDeclarationAST* ast) -> DeclarationResult;
  auto operator()(AttributeDeclarationAST* ast) -> DeclarationResult;
  auto operator()(ModuleImportDeclarationAST* ast) -> DeclarationResult;
  auto operator()(ParameterDeclarationAST* ast) -> DeclarationResult;
  auto operator()(AccessDeclarationAST* ast) -> DeclarationResult;
  auto operator()(ForRangeDeclarationAST* ast) -> DeclarationResult;
  auto operator()(StructuredBindingDeclarationAST* ast) -> DeclarationResult;
};

struct Codegen::FunctionBodyVisitor {
  Codegen& gen;

  [[nodiscard]] auto emitAnonymousUnionInitializer(SourceLocation sourceLoc,
                                                   ir::ValueRef thisPtr,
                                                   ClassSymbol* classSymbol,
                                                   FieldSymbol* field) -> bool;

  auto operator()(DefaultFunctionBodyAST* ast) -> FunctionBodyResult;
  auto operator()(CompoundStatementFunctionBodyAST* ast) -> FunctionBodyResult;
  auto operator()(TryStatementFunctionBodyAST* ast) -> FunctionBodyResult;
  auto emitBody(FunctionBodyAST* ast) -> FunctionBodyResult;
  auto operator()(DeleteFunctionBodyAST* ast) -> FunctionBodyResult;
};

struct Codegen::TemplateParameterVisitor {
  Codegen& gen;

  auto operator()(TemplateTypeParameterAST* ast) -> TemplateParameterResult;
  auto operator()(NonTypeTemplateParameterAST* ast) -> TemplateParameterResult;
  auto operator()(TypenameTypeParameterAST* ast) -> TemplateParameterResult;
  auto operator()(ConstraintTypeParameterAST* ast) -> TemplateParameterResult;
};

namespace {
[[nodiscard]] auto initializesMember(MemInitializerAST* initializer) -> bool {
  return symbol_cast<FieldSymbol>(initializer->symbol) != nullptr;
}
}  // namespace

auto Codegen::declaration(DeclarationAST* ast) -> DeclarationResult {
  if (ast) return visit(DeclarationVisitor{*this}, ast);
  return {};
}

auto Codegen::templateParameter(TemplateParameterAST* ast)
    -> TemplateParameterResult {
  if (ast) return visit(TemplateParameterVisitor{*this}, ast);
  return {};
}

auto Codegen::functionBody(FunctionBodyAST* ast) -> FunctionBodyResult {
  if (ast) return visit(FunctionBodyVisitor{*this}, ast);
  return {};
}

auto Codegen::nestedNamespaceSpecifier(NestedNamespaceSpecifierAST* ast)
    -> NestedNamespaceSpecifierResult {
  if (!ast) return {};

  return {};
}

auto Codegen::typeConstraint(TypeConstraintAST* ast) -> TypeConstraintResult {
  if (!ast) return {};

  auto nestedNameSpecifierResult =
      nestedNameSpecifier(ast->nestedNameSpecifier);

  for (auto node : ListView{ast->templateArgumentList}) {
    auto value = templateArgument(node);
  }

  return {};
}

auto Codegen::usingDeclarator(UsingDeclaratorAST* ast)
    -> UsingDeclaratorResult {
  if (!ast) return {};

  auto nestedNameSpecifierResult =
      nestedNameSpecifier(ast->nestedNameSpecifier);

  auto unqualifiedIdResult = unqualifiedId(ast->unqualifiedId);

  return {};
}

auto Codegen::lambdaSpecifier(LambdaSpecifierAST* ast)
    -> LambdaSpecifierResult {
  if (!ast) return {};

  return {};
}

void Codegen::DeclarationVisitor::allocateLocals(ScopeSymbol* block) {
  for (auto symbol : views::members(block)) {
    if (auto nestedBlock = symbol_cast<BlockSymbol>(symbol)) {
      allocateLocals(nestedBlock);
      continue;
    }
    if (auto params = symbol_cast<FunctionParametersSymbol>(symbol)) {
      allocateLocals(params);
      continue;
    }

    if (auto var = symbol_cast<VariableSymbol>(symbol)) {
      if (var->isStatic() || var->isThreadLocal()) continue;
      if (var->isStructuredBindingAlias()) continue;
      if (declaresImmediateObject(var)) continue;
      if (type_cast<UnresolvedBoundedArrayType>(var->type())) continue;

      auto local = gen.findOrCreateLocal(var);
      if (!local.has_value()) {
        gen.unit_->error(var->location(),
                         std::format("cannot allocate local variable '{}'",
                                     to_string(var->name())));
      }
    }
  }
}

auto Codegen::DeclarationVisitor::operator()(SimpleDeclarationAST* ast)
    -> DeclarationResult {
  if (!ast->initDeclaratorList) {
    for (auto specifier : ListView{ast->declSpecifierList}) {
      auto classSpecifier = ast_cast<ClassSpecifierAST>(specifier);
      if (!classSpecifier) continue;
      auto variable = classSpecifier->symbol->anonymousVariable();
      if (!variable) continue;
      if (gen.function_) {
        gen.emitLocalVariableInit(variable, variable->initializer());
      } else if (auto global = gen.findOrCreateGlobal(variable)) {
        gen.emitGlobalVarInit(variable, *global);
      }
    }
  }
  if (!gen.function_) {
    for (auto node : ListView{ast->initDeclaratorList}) {
      auto var = symbol_cast<VariableSymbol>(node->symbol);
      if (!var) continue;
      if (declaresImmediateObject(var)) continue;

      auto glo = gen.findOrCreateGlobal(var);
      if (!glo) {
        gen.unit_->error(node->initializer->firstSourceLocation(),
                         std::format("cannot create global variable '{}'",
                                     to_string(var->name())));
        continue;
      }

      gen.emitGlobalVarInit(var, *glo);
    }

    return {};
  }

  for (auto node : ListView{ast->initDeclaratorList}) {
    auto var = symbol_cast<VariableSymbol>(node->symbol);
    if (!var) continue;
    gen.emitLocalVariableInit(var, var->initializer());
  }

  return {};
}

void Codegen::emitLocalVariableInit(VariableSymbol* var,
                                    ExpressionAST* initializer) {
  if (var->isStructuredBindingAlias()) return;
  if (declaresImmediateObject(var)) return;
  const bool isVLA =
      type_cast<UnresolvedBoundedArrayType>(var->type()) != nullptr;
  const bool isConstructed =
      var->constructor() || traits.is_class_or_union(var->type());
  if (!isVLA && !initializer && !isConstructed) return;

  const auto loc = var->location();

  if (var->isStatic() || var->isThreadLocal()) {
    auto glo = findOrCreateGlobal(var);
    if (!glo) {
      unit_->error(
          initializer ? initializer->firstSourceLocation() : var->location(),
          std::format("cannot create static local variable '{}'",
                      to_string(var->name())));
      return;
    }
    emitStaticLocalVarInit(var, *glo, initializer);
    return;
  }

  auto local = findOrCreateLocal(var);

  if (!local.has_value()) {
    unit_->error(
        initializer ? initializer->firstSourceLocation() : var->location(),
        std::format("cannot find local variable '{}'", to_string(var->name())));
    return;
  }

  auto extension = LifetimeExtension{
      *this, lifetimeExtendedObjects(traits, initializer), var};

  if (traits.is_array(var->type())) {
    if (var->isConstexpr() && var->constValue()) {
      auto value = emitConstInitValue(loc, var->type(), *var->constValue());
      emitter_.store(loc, value, *local, getAlignment(var->type()));
    } else {
      emitArrayInitialization(loc, local.value(), var->type(),
                              var->constructor(), initializer);
    }
    addArrayCleanup(local.value(), var->type());
    return;
  }

  if (traits.is_class_or_union(var->type())) {
    auto registerCleanup = [&] {
      if (traits.has_trivial_destructor(var->type())) return;
      auto classType = unqualified_cast<ClassType>(var->type());
      if (!classType || !classType->symbol()) return;
      auto dtor = classType->symbol()->destructor();
      if (!dtor) return;
      addCleanup(local.value(), completeObjectDtor(dtor));
    };

    auto singleInitExpr = initializerExpression(initializer);
    if (ast_cast<BracedInitListAST>(singleInitExpr)) singleInitExpr = nullptr;

    if (var->isConstexpr() && var->constValue()) {
      auto value = emitConstInitValue(loc, var->type(), *var->constValue());
      emitter_.store(loc, value, *local, getAlignment(var->type()));
      registerCleanup();
      return;
    }

    if (singleInitExpr &&
        singleInitExpr->valueCategory == ValueCategory::kPrValue &&
        singleInitExpr->type &&
        traits.is_same(traits.remove_cv(singleInitExpr->type),
                       traits.remove_cv(var->type()))) {
      if (emitPrvalueInto(local.value(), var->type(), singleInitExpr,
                          initializer->firstSourceLocation())) {
        registerCleanup();
        return;
      }
    }

    if (auto ctor = var->constructor()) {
      auto arguments = constructorArguments(initializer);

      if (initializer && arguments.empty() &&
          requiresZeroInitialization(var->type(), ctor)) {
        emitZeroInitialization(loc, local.value(), var->type());
      }

      (void)emitCtorCall(
          initializer ? initializer->firstSourceLocation() : var->location(),
          ctor, local.value(), std::move(arguments), true);
      registerCleanup();
      return;
    }

    auto braced =
        ast_cast<BracedInitListAST>(Initializer{initializer}.clause());

    if (braced) {
      braced->type = var->type();
      emitAggregateInit(local.value(), var->type(), braced);
      registerCleanup();
      return;
    }
  }

  if (initializer) {
    auto initExpr = initializerExpression(initializer);

    if (traits.is_reference(var->type())) {
      emitReferenceInit(var, local.value(), initExpr, loc);
      return;
    }

    if (holdsClassValue(var->type())) {
      (void)emitPrvalueInto(local.value(), var->type(), initExpr, loc);
      return;
    }

    auto expressionResult = expression(initExpr);

    emitter_.store(loc, expressionResult.value, local.value(),
                   objectAccess(var->type(), getAlignment(var->type())));
  }
}

void Codegen::emitReferenceInit(Symbol* reference, ir::ValueRef address,
                                ExpressionAST* initExpr, SourceLocation loc,
                                ir::GlobalRef staticStorage) {
  if (auto element = listInitializedElement(traits, initExpr))
    initExpr = element;
  auto referenceType = reference->type();
  auto temporaries = materializedTemporaries(traits, initExpr);
  auto objects = lifetimeExtendedObjects(traits, initExpr);
  if (is_prvalue(initExpr)) objects.temporaries.push_back(initExpr);
  auto extension = LifetimeExtension{
      *this, std::move(objects), reference, staticStorage,
      temporaries.size() == 1 ? temporaries.front() : nullptr};
  if (temporaries.size() != 1 || temporaries.front() != initExpr) {
    auto expressionResult = expression(initExpr);
    emitter_.store(loc, expressionResult.value, address,
                   getAlignment(referenceType));
    return;
  }

  auto temporaryType = traits.remove_cv(initExpr->type);
  auto temporary = extension.temporaryStorage(initExpr, temporaryType, loc);
  (void)emitPrvalueInto(temporary, temporaryType, initExpr,
                        initExpr->firstSourceLocation());
  extension.extendObject(temporary, temporaryType, loc);
  emitter_.store(loc, temporary, address, getAlignment(referenceType));
}

auto Codegen::findOrCreateReferenceTemporary(
    Symbol* reference, const Type* temporaryType, ir::GlobalRef storage,
    std::size_t index, SourceLocation loc) -> ir::GlobalRef {
  auto name =
      ExternalNameEncoder{unit_}.encodeReferenceTemporary(reference, index);

  if (auto existing = this->findGlobal(name)) return existing;

  auto insertionGuard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);
  auto linkage = referenceTemporaryLinkage(emitter_.globalLinkage(storage));
  return this->declareGlobal(
      loc, {.name = name,
            .type = convertType(temporaryType),
            .linkage = linkage,
            .isConstant = false,
            .alignment = getAlignment(temporaryType),
            .initializer = ir::Initializer::zero(),
            .unknownLocation = false,
            .isThreadLocal =
                unit_->typeTraits().has_thread_storage_duration(reference)});
}

auto Codegen::DeclarationVisitor::operator()(AsmDeclarationAST* ast)
    -> DeclarationResult {
  for (auto node : ListView{ast->attributeList}) {
    auto value = gen.attributeSpecifier(node);
  }

  gen.inlineAsm(ast);

  return {};
}

auto Codegen::DeclarationVisitor::operator()(NamespaceAliasDefinitionAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(UsingDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(UsingEnumDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(UsingDirectiveAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(StaticAssertDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(ConstevalBlockDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(AliasDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(OpaqueEnumDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(FunctionDefinitionAST* ast)
    -> DeclarationResult {
  auto functionSymbol = ast->symbol;
  if (functionSymbol &&
      (functionSymbol->isConsteval() ||
       gen.unit_->typeTraits().is_deleted_function(functionSymbol)))
    return {};
  if (functionSymbol && functionSymbol->isTemplatePattern()) return {};
  if (functionSymbol && functionSymbol->hasPendingBody()) {
    cxx_runtime_error(
        std::format("the definition of '{}' was emitted before it was "
                    "instantiated",
                    to_string(functionSymbol->name())));
  }

  const auto functionType =
      functionSymbol ? type_cast<FunctionType>(functionSymbol->type())
                     : nullptr;

  if (!functionType) {
    gen.unit_->error(ast->firstSourceLocation(),
                     "unable to generate code for this function definition");
    return {};
  }

  const auto returnType = functionType->returnType();

  auto func = gen.findOrCreateFunctionBody(functionSymbol);

  if (gen.emitter_.functionHasBody(func)) return {};

  if (!gen.hasDiscardableLinkage(gen.emittedFunctionSymbol(functionSymbol)))
    gen.emitBaseObjectStructor(functionSymbol, func);

  auto naming =
      BlockNamingContext{gen, gen.blockNamingFunction(functionSymbol, func)};
  if (gen.debugInfo_) {
    gen.buildSubprogramAttr(functionSymbol, ast, func,
                            ast->firstSourceLocation());
  }
  auto result =
      emitFunctionDefinition(functionSymbol, ast, ast->functionBody, func);

  if (gen.completeObjectStructor(functionSymbol) ==
      Codegen::CompleteObjectStructor::kDuplicatedBody) {
    auto baseObjectFunc = gen.findOrCreateBaseObjectStructor(functionSymbol);
    if (baseObjectFunc && !gen.emitter_.functionHasBody(baseObjectFunc)) {
      auto baseObjectNaming = BlockNamingContext{
          gen, gen.blockNamingFunction(functionSymbol, baseObjectFunc)};
      if (gen.debugInfo_) {
        gen.buildSubprogramAttr(functionSymbol, ast, baseObjectFunc,
                                ast->firstSourceLocation());
      }
      (void)emitFunctionDefinition(functionSymbol, ast, ast->functionBody,
                                   baseObjectFunc);
    }
  }

  return result;
}

auto Codegen::DeclarationVisitor::emitFunctionDefinition(
    ScopeSymbol* definition, AST* ast, AST* body, ir::FunctionRef func)
    -> DeclarationResult {
  auto functionSymbol = symbol_cast<FunctionSymbol>(definition);
  const auto functionType = functionSymbol
                                ? gen.loweredFunctionType(functionSymbol)
                                : type_cast<FunctionType>(definition->type());
  const auto returnType = functionType->returnType();

  const auto needsExitValue = !gen.traits.is_void(returnType);

  const auto returnAbi =
      gen.classifyClassValueAbi(returnType, ClassValueAbiContext::Return);
  const bool sretReturn = returnAbi.kind == ClassValueAbi::Kind::Indirect;

  auto loc = ast->firstSourceLocation();

  auto scope = FunctionEmissionScope{gen, func};

  gen.returnType_ = returnType;

  gen.entryBlock_ = gen.emitter_.createBlock(func);
  auto inputs = gen.emitter_.functionParameterTypes(func);

  for (const auto& input : inputs) {
    (void)gen.emitter_.addBlockParameter(gen.entryBlock_, input, loc);
  }

  gen.exitBlock_ = gen.emitter_.createBlock(func);

  gen.emitter_.setInsertionBlock(gen.entryBlock_);

  if (sretReturn) {
    gen.exitValue_ = gen.emitter_.blockParameter(gen.entryBlock_, 0);
  } else if (needsExitValue) {
    auto exitValueLoc = body ? body->firstSourceLocation() : loc;
    auto exitValueType = gen.convertType(returnType);
    auto ptrType = gen.emitter_.pointerType(exitValueType);
    gen.exitValue_ = gen.emitter_.allocate(exitValueLoc, ptrType,
                                           gen.getAlignment(returnType));

    auto id = name_cast<Identifier>(definition->name());
    if (id && id->name() == "main" &&
        is_global_namespace(definition->parent())) {
      auto intTy = gen.convertType(gen.control()->getIntType());
      auto zeroOp = gen.emitter_.constantInt(loc, intTy, 0);

      gen.emitter_.store(exitValueLoc, zeroOp, gen.exitValue_,
                         gen.getAlignment(gen.control()->getIntType()));
    }
  }

  gen.currentFunctionSymbol_ = functionSymbol;

  ir::ValueRef thisValue;

  if (functionSymbol && functionSymbol->isImplicitObjectMemberFunction()) {
    auto classSymbol = symbol_cast<ClassSymbol>(functionSymbol->parent());
    auto thisType = gen.convertType(classSymbol->type());
    auto ptrType = gen.emitter_.pointerType(thisType);

    auto allocaOp = gen.newTemp(gen.traits.add_pointer(classSymbol->type()),
                                ast->firstSourceLocation());
    thisValue = allocaOp;

    if (gen.unit_->language() == LanguageKind::kCXX) {
      gen.attachDebugInfo(allocaOp, gen.traits.add_pointer(classSymbol->type()),
                          "this", 1);
    }

    gen.emitter_.store(
        loc,

        gen.emitter_.blockParameter(gen.entryBlock_, sretReturn ? 1 : 0),
        thisValue,
        gen.getAlignment(gen.traits.add_pointer(classSymbol->type())));
  }

  const auto implicitObjectArgumentType =
      gen.implicitObjectArgumentType(definition);
  const auto functionAbi = gen.computeFunctionAbi(functionType, functionSymbol,
                                                  implicitObjectArgumentType);

  FunctionParametersSymbol* params = nullptr;
  for (auto member : views::members(definition)) {
    params = symbol_cast<FunctionParametersSymbol>(member);
    if (!params) continue;

    const auto argumentCount =
        gen.emitter_.blockParameterCount(gen.entryBlock_);
    unsigned argc = sretReturn ? 1 : 0;
    unsigned debugArgc = 0;
    if (implicitObjectArgumentType) {
      ++argc;
      ++debugArgc;
    }
    if (gen.vttParameter(functionSymbol)) ++argc;
    auto parameterIndex = std::size_t{0};
    for (auto param : views::members(params)) {
      if (parameterIndex == functionAbi.arguments.size()) break;
      auto arg = symbol_cast<ParameterSymbol>(param);
      if (!arg) continue;
      if (gen.traits.is_void(arg->type())) continue;

      ++debugArgc;

      const auto& paramAbi = functionAbi.arguments[parameterIndex++];
      auto loc = arg->location();

      if (paramAbi.kind == ClassValueAbi::Kind::Indirect) {
        if (argc >= argumentCount) {
          gen.unit_->error(arg->location(),
                           std::format("unexpected argument for function '{}'",
                                       to_string(definition->name())));
          break;
        }
        gen.locals_.emplace(arg,
                            gen.emitter_.blockParameter(gen.entryBlock_, argc));
        ++argc;
        continue;
      }

      auto type = gen.convertType(arg->type());
      auto ptrType = gen.emitter_.pointerType(type);

      auto allocaOp =
          gen.emitter_.allocate(loc, ptrType, gen.getAlignment(arg->type()));

      gen.attachDebugInfo(allocaOp, arg, {}, debugArgc);

      if (paramAbi.kind == ClassValueAbi::Kind::Empty) {
        gen.locals_.emplace(arg, allocaOp);
        continue;
      }

      if (argc >= argumentCount) {
        gen.unit_->error(arg->location(),
                         std::format("unexpected argument for function '{}'",
                                     to_string(definition->name())));
        break;
      }

      if (paramAbi.kind == ClassValueAbi::Kind::Coerce) {
        std::vector<ir::ValueRef> values;
        for (std::size_t slot = 0; slot < paramAbi.slots.size(); ++slot) {
          values.push_back(gen.emitter_.blockParameter(gen.entryBlock_, argc));
          ++argc;
        }
        gen.abiStoreClassValue({}, arg->type(), paramAbi, values, allocaOp);
      } else {
        auto value = gen.emitter_.blockParameter(gen.entryBlock_, argc);
        ++argc;
        gen.emitter_.store(
            {}, value, allocaOp,
            gen.objectAccess(arg->type(), gen.getAlignment(arg->type())));
      }

      gen.locals_.emplace(arg, allocaOp);
    }
  }

  if (params) {
    std::vector<std::pair<ir::ValueRef, FunctionSymbol*>> destroyedInCallee;
    for (auto param : views::members(params)) {
      auto arg = symbol_cast<ParameterSymbol>(param);
      if (!arg || !gen.locals_.contains(arg)) continue;
      if (!isClassValueDestroyedInCallee(arg->type())) continue;
      auto classType = unqualified_cast<ClassType>(arg->type());
      auto destructor = classType->symbol()->resolvedDefinition()->destructor();
      if (!destructor) continue;
      destroyedInCallee.emplace_back(gen.locals_[arg],
                                     gen.completeObjectDtor(destructor));
    }

    if (!destroyedInCallee.empty()) {
      gen.pushCleanup();
      for (auto& [storage, destructor] : destroyedInCallee)
        gen.addCleanup(storage, destructor);
    }
  }

  auto principal =
      functionSymbol ? functionSymbol->structorPrincipal() : nullptr;
  if (principal && params) {
    std::vector<ir::ValueRef> paramStorage;
    for (auto param : views::members(params)) {
      if (symbol_cast<ParameterSymbol>(param))
        paramStorage.push_back(gen.locals_[param]);
    }

    auto bindAliases = [&](FunctionSymbol* fn) {
      if (!fn) return;
      auto fnParams = fn->functionParameters();
      if (!fnParams) return;
      std::size_t index = 0;
      for (auto param : views::members(fnParams)) {
        if (!symbol_cast<ParameterSymbol>(param)) continue;
        if (index >= paramStorage.size()) break;
        gen.locals_.emplace(param, paramStorage[index]);
        ++index;
      }
    };

    bindAliases(principal);
    if (principal->definition() != principal)
      bindAliases(principal->definition());
  }

  gen.thisValue_ = thisValue;

  allocateLocals(definition);

  if (auto statement = ast_cast<CompoundStatementAST>(body)) {
    emitFunctionBody(statement);
  } else {
    auto functionBody = functionSymbol->declaration()->functionBody;
    if (principal && principal->isDestructor() &&
        principal->completeObjectVariant() == functionSymbol) {
      auto principalDefinition =
          gen.emittedFunctionSymbol(principal)->resolvedDefinition();
      allocateLocals(principalDefinition);
      functionBody = principalDefinition->declaration()->functionBody;
    }

    if (gen.traits.is_nothrow_function(functionSymbol)) {
      gen.emitTerminateOnException([&] { emitFunctionBody(functionBody); },
                                   loc);
    } else {
      emitFunctionBody(functionBody);
    }
  }

  const auto endLoc = lastTokenLocation(ast);

  gen.emitter_.setInsertionBlock(gen.exitBlock_);

  if (gen.exitValue_) {
    if (sretReturn) {
      gen.emitter_.ret(endLoc, {});
    } else if (returnAbi.kind == ClassValueAbi::Kind::Coerce) {
      std::vector<ir::ValueRef> values;
      gen.abiLoadClassValue(endLoc, returnType, returnAbi, gen.exitValue_,
                            values);
      gen.emitter_.ret(endLoc, values);
    } else if (returnAbi.kind == ClassValueAbi::Kind::Empty) {
      gen.emitter_.ret(endLoc, {});
    } else {
      auto elementType =
          gen.emitter_.elementType(gen.emitter_.typeOf(gen.exitValue_));

      auto value = gen.emitter_.load(endLoc, elementType, gen.exitValue_,
                                     gen.getAlignment(returnType));

      gen.emitter_.ret(endLoc, {&value, 1});
    }
  } else if (gen.structorReturnsThis(functionSymbol) && gen.thisValue_) {
    auto classSymbol = symbol_cast<ClassSymbol>(functionSymbol->parent());

    auto thisPtr = gen.loadThisPointer(endLoc, classSymbol);

    gen.emitter_.ret(endLoc, {&thisPtr, 1});
  } else {
    gen.emitter_.ret(endLoc, {});
  }

  gen.resolveCleanupGotos();
  gen.emitter_.resolveFunctionControlFlow(gen.function_);

  return {};
}

auto Codegen::defineBlockInvoke(BlockLiteralSymbol* block,
                                std::string_view name) -> ir::FunctionRef {
  auto ast = block->declaration();
  auto functionType = type_cast<FunctionType>(block->type());
  const auto abi = computeFunctionAbi(functionType, nullptr,
                                      implicitObjectArgumentType(block));

  auto insertion = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  auto function = declareFunction(
      ast->caretLoc, ir::FunctionInfo{.name = name,
                                      .type = abi.signature,
                                      .linkage = ir::Linkage::Internal,
                                      .inlineKind = ir::InlineKind::Default,
                                      .parameters = abi.parameters,
                                      .resultAbi = abi.resultAbi});

  if (debugInfo_) buildBlockSubprogram(block, function);

  (void)DeclarationVisitor{*this}.emitFunctionDefinition(
      block, ast, ast->statement, function);

  return function;
}

Codegen::FunctionEmissionScope::FunctionEmissionScope(Codegen& gen,
                                                      ir::FunctionRef function)
    : gen_(gen),
      body_(gen.emitter_, function),
      function_(std::exchange(gen.function_, function)),
      entryBlock_(std::exchange(gen.entryBlock_, {})),
      exitBlock_(std::exchange(gen.exitBlock_, {})),
      exitValue_(std::exchange(gen.exitValue_, {})),
      returnType_(gen.returnType_),
      thisValue_(std::exchange(gen.thisValue_, {})),
      thisClass_(std::exchange(gen.thisClass_, nullptr)),
      defaultInitializerObject_(
          std::exchange(gen.defaultInitializerObject_, {})),
      targetValue_(std::exchange(gen.targetValue_, {})),
      targetExpression_(std::exchange(gen.targetExpression_, nullptr)),
      currentFunctionSymbol_(
          std::exchange(gen.currentFunctionSymbol_, nullptr)),
      inlinedConstructor_(std::exchange(gen.inlinedConstructor_, nullptr)),
      locals_(std::exchange(gen.locals_, {})),
      underalignedAddresses_(std::exchange(gen.underalignedAddresses_, {})),
      loop_(std::exchange(gen.loop_, {})),
      switch_(std::exchange(gen.switch_, {})),
      cleanupStack_(std::exchange(gen.cleanupStack_, {})),
      lifetimeExtension_(std::exchange(gen.lifetimeExtension_, nullptr)),
      cleanupLabels_(std::exchange(gen.cleanupLabels_, {})),
      cleanupGotos_(std::exchange(gen.cleanupGotos_, {})),
      exceptionScopes_(std::exchange(gen.exceptionScopes_, {})),
      unwinding_(std::exchange(gen.unwinding_, {})),
      resultObjectOwner_(std::exchange(gen.resultObjectOwner_, nullptr)),
      resultObjectInitialized_(
          std::exchange(gen.resultObjectInitialized_, false)),
      resultObjectSubobject_(
          std::exchange(gen.resultObjectSubobject_, nullptr)),
      conditionalEvaluationDepth_(
          std::exchange(gen.conditionalEvaluationDepth_, 0)),
      resultObjectAddress_(std::exchange(gen.resultObjectAddress_, {})) {}

Codegen::FunctionEmissionScope::~FunctionEmissionScope() {
  gen_.function_ = function_;
  gen_.entryBlock_ = entryBlock_;
  gen_.exitBlock_ = exitBlock_;
  gen_.exitValue_ = exitValue_;
  gen_.returnType_ = returnType_;
  gen_.thisValue_ = thisValue_;
  gen_.thisClass_ = thisClass_;
  gen_.defaultInitializerObject_ = defaultInitializerObject_;
  gen_.targetValue_ = targetValue_;
  gen_.targetExpression_ = targetExpression_;
  gen_.currentFunctionSymbol_ = currentFunctionSymbol_;
  gen_.inlinedConstructor_ = inlinedConstructor_;
  gen_.locals_ = std::move(locals_);
  gen_.underalignedAddresses_ = std::move(underalignedAddresses_);
  gen_.loop_ = loop_;
  gen_.switch_ = std::move(switch_);
  gen_.cleanupStack_ = std::move(cleanupStack_);
  gen_.lifetimeExtension_ = lifetimeExtension_;
  gen_.cleanupLabels_ = std::move(cleanupLabels_);
  gen_.cleanupGotos_ = std::move(cleanupGotos_);
  gen_.exceptionScopes_ = std::move(exceptionScopes_);
  gen_.unwinding_ = std::move(unwinding_);
  gen_.resultObjectOwner_ = resultObjectOwner_;
  gen_.resultObjectInitialized_ = resultObjectInitialized_;
  gen_.resultObjectSubobject_ = resultObjectSubobject_;
  gen_.conditionalEvaluationDepth_ = conditionalEvaluationDepth_;
  gen_.resultObjectAddress_ = resultObjectAddress_;
}

void Codegen::DeclarationVisitor::emitFunctionBody(FunctionBodyAST* body) {
  (void)gen.functionBody(body);
  gen.emitBranchWithCleanups(lastTokenLocation(body), gen.exitBlock_, 0);
}

void Codegen::DeclarationVisitor::emitFunctionBody(CompoundStatementAST* body) {
  gen.statement(body);
  gen.emitBranchWithCleanups(lastTokenLocation(body), gen.exitBlock_, 0);
}

auto Codegen::DeclarationVisitor::operator()(TemplateDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(ConceptDefinitionAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(DeductionGuideAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(ExplicitInstantiationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(ExportDeclarationAST* ast)
    -> DeclarationResult {
  auto declarationResult = gen.declaration(ast->declaration);

  return {};
}

auto Codegen::DeclarationVisitor::operator()(ExportCompoundDeclarationAST* ast)
    -> DeclarationResult {
  for (auto node : ListView{ast->declarationList}) {
    auto value = gen.declaration(node);
  }

  return {};
}

auto Codegen::DeclarationVisitor::operator()(LinkageSpecificationAST* ast)
    -> DeclarationResult {
  for (auto node : ListView{ast->declarationList}) {
    auto value = gen.declaration(node);
  }

  return {};
}

auto Codegen::DeclarationVisitor::operator()(NamespaceDefinitionAST* ast)
    -> DeclarationResult {
  for (auto node : ListView{ast->attributeList}) {
    auto value = gen.attributeSpecifier(node);
  }

  for (auto node : ListView{ast->nestedNamespaceSpecifierList}) {
    auto value = gen.nestedNamespaceSpecifier(node);
  }

  for (auto node : ListView{ast->extraAttributeList}) {
    auto value = gen.attributeSpecifier(node);
  }

  for (auto node : ListView{ast->declarationList}) {
    auto value = gen.declaration(node);
  }

  return {};
}

auto Codegen::DeclarationVisitor::operator()(EmptyDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(AttributeDeclarationAST* ast)
    -> DeclarationResult {
  for (auto node : ListView{ast->attributeList}) {
    auto value = gen.attributeSpecifier(node);
  }

  return {};
}

auto Codegen::DeclarationVisitor::operator()(ModuleImportDeclarationAST* ast)
    -> DeclarationResult {
  auto importNameResult = gen.importName(ast->importName);

  for (auto node : ListView{ast->attributeList}) {
    auto value = gen.attributeSpecifier(node);
  }

  return {};
}

auto Codegen::DeclarationVisitor::operator()(ParameterDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(AccessDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(ForRangeDeclarationAST* ast)
    -> DeclarationResult {
  return {};
}

auto Codegen::DeclarationVisitor::operator()(
    StructuredBindingDeclarationAST* ast) -> DeclarationResult {
  if (!gen.function_) return {};

  if (auto hidden = ast->binding.hiddenVariable) {
    auto variable = symbol_cast<VariableSymbol>(hidden->symbol);
    if (variable) gen.emitLocalVariableInit(variable, variable->initializer());
  }
  for (auto node : ListView{ast->binding.bindingDeclaratorList}) {
    auto variable = symbol_cast<VariableSymbol>(node->symbol);
    if (variable) gen.emitLocalVariableInit(variable, variable->initializer());
  }

  return {};
}

auto Codegen::FunctionBodyVisitor::operator()(DefaultFunctionBodyAST* ast)
    -> FunctionBodyResult {
  auto functionSymbol = gen.currentFunctionSymbol_;
  if (!functionSymbol) return {};

  auto classSymbol = symbol_cast<ClassSymbol>(functionSymbol->parent());
  if (!classSymbol) return {};

  auto sourceLoc = ast->firstSourceLocation();
  if (!sourceLoc) sourceLoc = functionSymbol->location();
  auto loc = sourceLoc;

  if (functionSymbol->isDestructor()) {
    auto destructionScope = CleanupScopeGuard{gen, loc};
    gen.addDestructorSubobjectCleanups(loc, functionSymbol);
    gen.emitCtorVtableInit(functionSymbol, loc);
    return {};
  }

  const bool isCopyAssign =
      classSymbol->isCopyAssignmentOperator(functionSymbol);
  const bool isMoveAssign =
      classSymbol->isMoveAssignmentOperator(functionSymbol);

  if (!functionSymbol->isConstructor() && !isCopyAssign && !isMoveAssign)
    return {};

  auto thisPtr = gen.loadThisPointer(loc, classSymbol);

  auto layout = classSymbol->layout();

  if (isCopyAssign || isMoveAssign) {
    if (classSymbol->isUnion()) {
      auto otherPtr = gen.emitter_.blockParameter(gen.entryBlock_, 1);
      auto objectType = gen.convertType(classSymbol->type());
      auto value = gen.emitter_.load(loc, objectType, otherPtr,
                                     gen.getAlignment(classSymbol->type()));
      gen.emitter_.store(loc, value, thisPtr,
                         gen.getAlignment(classSymbol->type()));

      if (gen.exitValue_) {
        gen.emitter_.store(loc, thisPtr, gen.exitValue_,
                           gen.getAlignment(gen.control()->getPointerType(
                               classSymbol->type())));
      }
    }

    return {};
  }

  auto constructionScope = CleanupScopeGuard{gen, loc};

  const bool isCopyCtor = classSymbol->isCopyConstructor(functionSymbol);
  const bool isMoveCtor = classSymbol->isMoveConstructor(functionSymbol);

  if (isCopyCtor || isMoveCtor) {
    if (classSymbol->isUnion()) {
      auto otherPtr = gen.emitter_.blockParameter(gen.entryBlock_, 1);
      auto objectType = gen.convertType(classSymbol->type());
      auto value = gen.emitter_.load(loc, objectType, otherPtr,
                                     gen.getAlignment(classSymbol->type()));
      gen.emitter_.store(loc, value, thisPtr,
                         gen.getAlignment(classSymbol->type()));
    }

    return {};
  }

  for (auto subobject : gen.subobjectsInDeclarationOrder(classSymbol)) {
    if (auto base = symbol_cast<BaseClassSymbol>(subobject)) {
      gen.emitSubobjectDefaultConstruction(ast->firstSourceLocation(), thisPtr,
                                           classSymbol, base);
    }
  }

  gen.emitCtorVtableInit(functionSymbol, loc);

  for (auto subobject : gen.subobjectsInDeclarationOrder(classSymbol)) {
    if (symbol_cast<BaseClassSymbol>(subobject)) continue;
    auto field = symbol_cast<FieldSymbol>(subobject);

    if (field) {
      if (auto initializer = field->initializer()) {
        gen.emitFieldInitializer(
            ast->firstSourceLocation(), field,
            gen.subobjectAddress(loc, thisPtr, classSymbol, field),
            initializer);
        gen.addSubobjectCleanup(
            loc, gen.subobjectAddress(loc, thisPtr, classSymbol, field),
            field->type(), true);
        continue;
      }

      if (emitAnonymousUnionInitializer(ast->firstSourceLocation(), thisPtr,
                                        classSymbol, field))
        continue;
    }

    gen.emitSubobjectDefaultConstruction(ast->firstSourceLocation(), thisPtr,
                                         classSymbol, subobject);
  }

  return {};
}

void Codegen::emitFieldInitializer(SourceLocation sourceLoc, FieldSymbol* field,
                                   ir::ValueRef fieldPtr,
                                   ExpressionAST* initializer) {
  if (!fieldPtr || !initializer) return;
  auto fullExpression = FullExpression{*this, lastTokenLocation(initializer)};

  auto loc = sourceLoc;

  auto fieldType = traits.remove_cv(field->type());
  auto classType = type_cast<ClassType>(fieldType);

  if (!classType) {
    if (traits.is_array(fieldType)) {
      emitArrayInitialization(loc, fieldPtr, field->type(),
                              field->constructor(), initializer);
      return;
    }

    if (auto braced = ast_cast<BracedInitListAST>(initializer)) {
      if (!braced->type) braced->type = field->type();
    }

    if (holdsClassValue(fieldType)) {
      (void)emitPrvalueInto(fieldPtr, field->type(), initializer, loc, field);
      return;
    }

    auto initResult = expression(initializer);
    emitter_.store(loc, initResult.value, fieldPtr,
                   objectAccess(field->type(), getAlignment(field->type())));
    return;
  }

  auto expr = Initializer{initializer}.clause();

  if (auto paren = ast_cast<ParenInitializerAST>(expr)) {
    if (auto ctor = field->constructor()) {
      std::vector<ExpressionResult> args;
      for (auto arg : ListView{Initializer{paren}.expressionList()})
        args.push_back(expression(arg));
      (void)emitCtorCall(sourceLoc, ctor, fieldPtr, args,
                         /*completeObject=*/true, {},
                         field->isNoUniqueAddress());
      return;
    }
    expr = Initializer{paren}.singleExpression();
    if (!expr) return;
  }

  if (auto braced = ast_cast<BracedInitListAST>(expr)) {
    if (auto ctor = field->constructor()) {
      const auto passListWhole =
          braced->type &&
          !traits.is_same(traits.remove_cv(braced->type), fieldType);
      std::vector<ExpressionResult> args;
      if (passListWhole) {
        args.push_back(expression(braced));
      } else {
        for (auto it = Initializer{braced}.expressionList(); it; it = it->next)
          args.push_back(expression(it->value));
      }
      (void)emitCtorCall(sourceLoc, ctor, fieldPtr, args,
                         /*completeObject=*/true, {},
                         field->isNoUniqueAddress());
    } else {
      if (!braced->type) braced->type = field->type();
      emitAggregateInit(fieldPtr, field->type(), braced, {}, field);
    }
    return;
  }

  while (auto cast = ast_cast<ImplicitCastExpressionAST>(expr)) {
    if (cast->castKind != ImplicitCastKind::kTemporaryMaterializationConversion)
      break;
    expr = cast->expression;
  }

  const auto isSameClassPrvalue =
      expr->valueCategory == ValueCategory::kPrValue && expr->type &&
      traits.is_same(traits.remove_cv(expr->type), fieldType);

  if (!isSameClassPrvalue) {
    if (auto ctor = field->constructor()) {
      std::vector<ExpressionResult> args;
      args.push_back(expression(expr));
      (void)emitCtorCall(sourceLoc, ctor, fieldPtr, args,
                         /*completeObject=*/true, {},
                         field->isNoUniqueAddress());
      return;
    }
  }

  (void)emitPrvalueInto(fieldPtr, field->type(), expr, sourceLoc, field);
}

auto Codegen::FunctionBodyVisitor::emitAnonymousUnionInitializer(
    SourceLocation sourceLoc, ir::ValueRef thisPtr, ClassSymbol* classSymbol,
    FieldSymbol* field) -> bool {
  auto unionType = unqualified_cast<ClassType>(field->type());
  if (!unionType || !unionType->symbol()) return false;

  auto unionSymbol = unionType->symbol()->resolvedDefinition();
  if (!unionSymbol->isUnion() || unionSymbol->name()) return false;

  auto loc = sourceLoc;

  auto unionPtr = gen.subobjectAddress(loc, thisPtr, classSymbol, field);
  if (!unionPtr) return false;

  for (auto member : views::members(unionSymbol) | views::non_static_fields) {
    auto initializer = member->initializer();
    if (!initializer) continue;

    gen.emitFieldInitializer(
        sourceLoc, member,
        gen.subobjectAddress(loc, unionPtr, unionSymbol, member), initializer);
    return true;
  }

  return false;
}

auto Codegen::FunctionBodyVisitor::emitBody(FunctionBodyAST* ast)
    -> FunctionBodyResult {
  auto constructionScope = CleanupScopeGuard{gen, lastTokenLocation(ast)};
  gen.addDestructorSubobjectCleanups(ast->firstSourceLocation(),
                                     gen.currentFunctionSymbol_);
  auto initializers = ListView{ctor_initializers(gen.currentFunctionSymbol_)};
  for (auto node : initializers) {
    if (initializesMember(node)) continue;
    auto value = gen.memInitializer(node);
  }

  if (gen.currentFunctionSymbol_) {
    auto loc = ast->firstSourceLocation();
    gen.emitCtorVtableInit(gen.currentFunctionSymbol_, loc);
  }

  for (auto node : initializers) {
    if (!initializesMember(node)) continue;
    auto value = gen.memInitializer(node);
  }

  gen.statement(body_statement(ast));

  return {};
}

auto Codegen::FunctionBodyVisitor::operator()(
    CompoundStatementFunctionBodyAST* ast) -> FunctionBodyResult {
  return emitBody(ast);
}

auto Codegen::FunctionBodyVisitor::operator()(TryStatementFunctionBodyAST* ast)
    -> FunctionBodyResult {
  if (gen.unit_->config().exceptionsEnabled) {
    auto symbol = gen.currentFunctionSymbol_;
    auto rethrow = symbol && (symbol->isConstructor() ||
                              name_cast<DestructorId>(symbol->name()));
    gen.emitTry([&] { (void)emitBody(ast); }, ast->handlerList,
                ast->firstSourceLocation(), rethrow);
    return {};
  }

  return emitBody(ast);
}

auto Codegen::FunctionBodyVisitor::operator()(DeleteFunctionBodyAST* ast)
    -> FunctionBodyResult {
  return {};
}

auto Codegen::TemplateParameterVisitor::operator()(
    TemplateTypeParameterAST* ast) -> TemplateParameterResult {
  for (auto node : ListView{ast->templateParameterList}) {
    auto value = gen.templateParameter(node);
  }

  auto requiresClauseResult = gen.requiresClause(ast->requiresClause);

  auto idExpressionResult = gen.expression(ast->idExpression);

  return {};
}

auto Codegen::TemplateParameterVisitor::operator()(
    NonTypeTemplateParameterAST* ast) -> TemplateParameterResult {
  auto declarationResult = gen.declaration(ast->declaration);

  return {};
}

auto Codegen::TemplateParameterVisitor::operator()(
    TypenameTypeParameterAST* ast) -> TemplateParameterResult {
  auto typeIdResult = gen.typeId(ast->typeId);

  return {};
}

auto Codegen::TemplateParameterVisitor::operator()(
    ConstraintTypeParameterAST* ast) -> TemplateParameterResult {
  auto typeConstraintResult = gen.typeConstraint(ast->typeConstraint);
  auto typeIdResult = gen.typeId(ast->typeId);

  return {};
}

}  // namespace cxx
