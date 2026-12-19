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
#include <cxx/codegen/codegen.h>
#include <cxx/control.h>
#include <cxx/memory_layout.h>
#include <cxx/symbols.h>
#include <cxx/translation_unit.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>
#include <cxx/util.h>

#include <algorithm>
#include <ranges>

namespace cxx {

auto Codegen::findOrCreateRuntimeFunction(SourceLocation loc,
                                          std::string_view name,
                                          std::vector<ir::TypeRef> parameters,
                                          std::vector<ir::TypeRef> results)
    -> ir::FunctionRef {
  if (auto existing = findFunction(name)) return existing;

  auto guard = ir::InsertionGuard(emitter_);
  emitter_.setModuleInsertionPoint(true);

  auto functionType = emitter_.functionType(parameters, results, false);

  return declareFunction(
      loc,
      {.name = name, .type = functionType, .linkage = ir::Linkage::External});
}

auto Codegen::exceptionObjectDestructor(SourceLocation loc,
                                        const Type* exceptionType)
    -> ir::ValueRef {
  auto bytePointer = emitter_.pointerType(emitter_.integerType(8));

  auto classType = unqualified_cast<ClassType>(exceptionType);
  if (!classType || traits.has_trivial_destructor(exceptionType))
    return emitter_.nullPointer(loc, bytePointer);

  auto destructor = classType->symbol()->resolvedDefinition()->destructor();
  if (!destructor) return emitter_.nullPointer(loc, bytePointer);

  auto function = findOrCreateFunction(completeObjectDtor(destructor));
  return emitter_.addressOfSymbol(loc, bytePointer, functionName(function));
}

void Codegen::emitThrow(ThrowExpressionAST* ast) {
  auto loc = ast->throwLoc;
  auto bytePointer = emitter_.pointerType(emitter_.integerType(8));

  if (!ast->expression) {
    auto rethrow = findOrCreateRuntimeFunction(loc, "__cxa_rethrow", {}, {});
    (void)emitCallWithUnwind(loc, {.callee = functionName(rethrow)});
    emitter_.unreachable(loc);
    emitter_.setInsertionBlock(newBlock());
    return;
  }

  auto exceptionType = ast->expression->type;
  auto sizeType = convertType(control()->getSizeType());

  auto allocate = findOrCreateRuntimeFunction(loc, "__cxa_allocate_exception",
                                              {sizeType}, {bytePointer});
  std::vector<ir::ValueRef> allocationArguments{emitter_.constantInt(
      loc, sizeType, static_cast<std::int64_t>(getSize(exceptionType)))};
  std::vector<ir::TypeRef> allocationResults{bytePointer};
  auto exceptionObject = emitter_
                             .call(loc, {.callee = functionName(allocate),
                                         .arguments = allocationArguments,
                                         .results = allocationResults})
                             .front();

  auto objectAddress = emitter_.bitcast(
      loc, emitter_.pointerType(convertType(exceptionType)), exceptionObject);
  pushCleanup();
  auto freeException = findOrCreateRuntimeFunction(loc, "__cxa_free_exception",
                                                   {bytePointer}, {});
  pushCleanupEntry(cleanupStack_.back(),
                   {.address = exceptionObject,
                    .destructor = {.runtimeFunction = freeException},
                    .exceptionalOnly = true});
  (void)emitPrvalueInto(objectAddress, exceptionType, ast->expression, loc);
  cancelCleanup(exceptionObject);
  popCleanup(loc);

  auto throwFunction = findOrCreateRuntimeFunction(
      loc, "__cxa_throw", {bytePointer, bytePointer, bytePointer}, {});
  std::vector<ir::ValueRef> throwArguments{
      exceptionObject, typeInfoAddress(loc, exceptionType),
      exceptionObjectDestructor(loc, exceptionType)};
  (void)emitCallWithUnwind(loc, {.callee = functionName(throwFunction),
                                 .arguments = throwArguments});
  emitter_.unreachable(loc);
  emitter_.setInsertionBlock(newBlock());
}

void Codegen::ensureExceptionPersonality(SourceLocation loc) {
  constexpr std::string_view name = "__gxx_personality_v0";
  if (!findFunction(name)) {
    auto guard = ir::InsertionGuard{emitter_};
    emitter_.setModuleInsertionPoint(true);
    auto type = emitter_.functionType({}, {emitter_.integerType(32)}, true);
    (void)declareFunction(loc, {.name = name, .type = type});
  }
  emitter_.functionPersonality(function_, name);
}

auto Codegen::isNonThrowingCall(FunctionSymbol* function,
                                const FunctionType* functionType) const
    -> bool {
  if (function) return traits.is_nothrow_function(function);
  return functionType && functionType->isNoexcept();
}

auto Codegen::isNonThrowingCleanup(const CleanupCallee& callee) const -> bool {
  if (callee.function) return isNonThrowingCall(callee.function, nullptr);
  return !callee.potentiallyThrowing;
}

auto Codegen::emitCallWithUnwind(SourceLocation loc, ir::CallInfo info,
                                 bool nounwind) -> std::vector<ir::ValueRef> {
  if (!unit_->config().exceptionsEnabled ||
      info.kind == ir::CallKind::Builtin || nounwind)
    return emitter_.call(loc, info);
  if (exceptionScopes_.empty() && !hasCleanups())
    return emitter_.call(loc, info);
  auto context = SourceContextGuard{options_.sourceObserver,
                                    SyntheticSourceContext::Unwind};
  ensureExceptionPersonality(loc);
  auto normal = newBlock();
  info.normalDestination = normal;
  info.unwindDestination = landingPad(loc);
  auto results = emitter_.call(loc, info);
  emitter_.setInsertionBlock(normal);
  return results;
}

void Codegen::ensureExceptionSlots(SourceLocation loc) {
  if (unwinding_.exceptionSlot) return;
  unwinding_.exceptionSlot =
      newTemp(control()->getPointerType(control()->getVoidType()), loc);
  unwinding_.selectorSlot = newTemp(control()->getIntType(), loc);
}

auto Codegen::loadExceptionSlots(SourceLocation loc)
    -> std::pair<ir::ValueRef, ir::ValueRef> {
  ensureExceptionSlots(loc);
  auto exceptionType = control()->getPointerType(control()->getVoidType());
  auto exception =
      emitter_.load(loc, emitter_.pointerType(emitter_.integerType(8)),
                    unwinding_.exceptionSlot, getAlignment(exceptionType));
  auto selector =
      emitter_.load(loc, emitter_.integerType(32), unwinding_.selectorSlot, 4);
  return {exception, selector};
}

auto Codegen::landingPad(SourceLocation loc) -> ir::BlockRef {
  auto destination = unwindDestination(loc);
  if (auto found = unwinding_.landingPads.find(destination);
      found != unwinding_.landingPads.end())
    return found->second;
  auto guard = ir::InsertionGuard{emitter_};
  emitter_.setInsertionPoint(
      {.kind = ir::InsertionPoint::Kind::AfterAllocations,
       .block = entryBlock_});
  auto pointer = emitter_.pointerType(emitter_.integerType(8));
  std::vector<ir::ValueRef> clauses;
  std::vector<const Type*> caught;
  bool catchesAll = false;
  for (auto scope = exceptionScopes_.rbegin(); scope != exceptionScopes_.rend();
       ++scope) {
    if (scope->terminates) {
      clauses.push_back(emitter_.nullPointer(loc, pointer));
      catchesAll = true;
      break;
    }
    for (auto handler : ListView{scope->handlers}) {
      auto declaration =
          ast_cast<TypeExceptionDeclarationAST>(handler->exceptionDeclaration);
      if (!declaration) {
        clauses.push_back(emitter_.nullPointer(loc, pointer));
        catchesAll = true;
        break;
      }
      auto type = traits.remove_cvref(declaration->symbol->type());
      if (std::ranges::contains(caught, type)) continue;
      caught.push_back(type);
      clauses.push_back(typeInfoAddress(loc, type));
    }
    if (catchesAll) break;
  }
  ensureExceptionSlots(loc);
  auto pad = newBlock();
  unwinding_.landingPads.emplace(destination, pad);
  emitter_.setInsertionBlock(pad);
  auto landing =
      emitter_.landingPad(loc, clauses, !catchesAll && hasCleanups());
  auto exceptionType = control()->getPointerType(control()->getVoidType());
  emitter_.store(loc, landing[0], unwinding_.exceptionSlot,
                 getAlignment(exceptionType));
  emitter_.store(loc, landing[1], unwinding_.selectorSlot, 4);
  branch(loc, destination);
  return pad;
}

auto Codegen::Unwinding::StateHash::operator()(const State& state) const
    -> std::size_t {
  auto seed = std::hash<ir::BlockRef>{}(state.base);
  for (const auto& scope : state.scopes) {
    hash_combine(seed, scope.has_value());
    if (!scope) continue;
    hash_combine(seed, scope->version);
    hash_combine(seed, scope->innermostSequence);
  }
  return seed;
}

auto Codegen::Unwinding::CleanupKeyHash::operator()(const CleanupKey& key) const
    -> std::size_t {
  auto seed = std::hash<ir::BlockRef>{}(key.next);
  hash_combine(seed, key.sequence);
  hash_combine(seed, std::hash<ir::ValueRef>{}(key.initializedCount));
  return seed;
}

auto Codegen::unwindDestination(SourceLocation loc) -> ir::BlockRef {
  ir::BlockRef base;
  std::size_t depth = 0;
  if (exceptionScopes_.empty()) {
    base = resumeBlock(loc);
  } else {
    auto& scope = exceptionScopes_.back();
    scope.reached = true;
    base = scope.dispatch;
    depth = scope.cleanupDepth;
  }
  std::vector<std::size_t> sizes;
  for (auto i = depth; i < cleanupStack_.size(); ++i)
    sizes.push_back(cleanupStack_[i].entries.size());
  std::vector<std::pair<Unwinding::State, CleanupScope::Entry>> pending;
  auto destination = base;
  for (;;) {
    auto state = unwindState(base, depth, sizes);
    if (auto found = unwinding_.destinations.find(state);
        found != unwinding_.destinations.end()) {
      destination = found->second;
      break;
    }
    auto innermost = innermostCleanupScope(depth, sizes);
    if (!innermost) break;
    auto& size = sizes[*innermost - depth];
    --size;
    pending.emplace_back(std::move(state),
                         cleanupStack_[*innermost].entries[size]);
  }
  for (auto& [state, cleanup] : std::views::reverse(pending)) {
    destination = exceptionalCleanup(loc, cleanup, destination);
    unwinding_.destinations.emplace(std::move(state), destination);
  }
  return destination;
}

auto Codegen::unwindState(ir::BlockRef base, std::size_t depth,
                          std::span<const std::size_t> sizes) const
    -> Unwinding::State {
  Unwinding::State state{.base = base};
  for (auto i = depth; i < cleanupStack_.size(); ++i) {
    const auto& scope = cleanupStack_[i];
    if (auto size = sizes[i - depth]) {
      state.scopes.emplace_back(Unwinding::ScopeState{
          .version = scope.version,
          .innermostSequence = scope.entries[size - 1].sequence});
    } else if (scope.isFullExpression) {
      state.scopes.emplace_back(std::nullopt);
    }
  }
  return state;
}

auto Codegen::innermostCleanupScope(std::size_t depth,
                                    std::span<const std::size_t> sizes) const
    -> std::optional<std::size_t> {
  std::optional<std::size_t> innermost;
  std::uint64_t innermostSequence = 0;
  for (auto scope = cleanupStack_.size(); scope-- > depth;) {
    if (auto size = sizes[scope - depth]) {
      auto sequence = cleanupStack_[scope].entries[size - 1].sequence;
      if (!innermost || sequence > innermostSequence) {
        innermost = scope;
        innermostSequence = sequence;
      }
    }
    if (innermost && cleanupStack_[scope].isFullExpression) break;
  }
  return innermost;
}

auto Codegen::exceptionalCleanup(SourceLocation loc,
                                 const CleanupScope::Entry& cleanup,
                                 ir::BlockRef next) -> ir::BlockRef {
  auto key =
      Unwinding::CleanupKey{.next = next,
                            .sequence = cleanup.sequence,
                            .initializedCount = cleanup.initializedCount};
  if (auto found = unwinding_.cleanups.find(key);
      found != unwinding_.cleanups.end())
    return found->second;
  auto block = newBlock();
  unwinding_.cleanups.emplace(key, block);
  auto guard = ir::InsertionGuard{emitter_};
  emitter_.setInsertionBlock(block);
  auto enclosingCleanups = std::exchange(cleanupStack_, {});
  emitCleanupSnapshot(loc, {cleanup}, true);
  cleanupStack_ = std::move(enclosingCleanups);
  branch(loc, next);
  return block;
}

auto Codegen::resumeBlock(SourceLocation loc) -> ir::BlockRef {
  if (unwinding_.resume) return unwinding_.resume;
  unwinding_.resume = newBlock();
  auto guard = ir::InsertionGuard{emitter_};
  emitter_.setInsertionBlock(unwinding_.resume);
  auto [exception, selector] = loadExceptionSlots(loc);
  emitter_.resumeException(loc, exception, selector);
  return unwinding_.resume;
}

void Codegen::emitTerminateOnException(const std::function<void()>& body,
                                       SourceLocation loc) {
  if (!unit_->config().exceptionsEnabled) {
    body();
    return;
  }
  auto pointer = emitter_.pointerType(emitter_.integerType(8));
  auto dispatch = newBlock();
  auto merge = newBlock();
  exceptionScopes_.push_back({.handlers = nullptr,
                              .dispatch = dispatch,
                              .cleanupDepth = cleanupStack_.size(),
                              .terminates = true});
  body();
  branch(loc, merge);
  auto reached = exceptionScopes_.back().reached;
  exceptionScopes_.pop_back();
  if (!reached) {
    emitter_.eraseBlock(dispatch);
    emitter_.setInsertionBlock(merge);
    return;
  }
  emitter_.setInsertionBlock(dispatch);
  auto exception = loadExceptionSlots(loc).first;
  auto beginCatch = findOrCreateRuntimeFunction(loc, "__cxa_begin_catch",
                                                {pointer}, {pointer});
  std::vector<ir::ValueRef> arguments{exception};
  std::vector<ir::TypeRef> results{pointer};
  (void)emitter_.call(loc, {.callee = functionName(beginCatch),
                            .arguments = arguments,
                            .results = results});
  auto terminate = findOrCreateRuntimeFunction(loc, "_ZSt9terminatev", {}, {});
  (void)emitter_.call(loc, {.callee = functionName(terminate)});
  emitter_.unreachable(loc);
  emitter_.setInsertionBlock(merge);
}

void Codegen::emitTry(const std::function<void()>& body,
                      List<HandlerAST*>* handlers, SourceLocation loc,
                      bool rethrowOnFallthrough) {
  auto pointer = emitter_.pointerType(emitter_.integerType(8));
  auto dispatch = newBlock();
  auto merge = newBlock();
  exceptionScopes_.push_back({.handlers = handlers,
                              .dispatch = dispatch,
                              .cleanupDepth = cleanupStack_.size()});
  body();
  branch(loc, merge);
  auto reached = exceptionScopes_.back().reached;
  exceptionScopes_.pop_back();
  if (!reached) {
    emitter_.eraseBlock(dispatch);
    emitter_.setInsertionBlock(merge);
    return;
  }
  emitter_.setInsertionBlock(dispatch);
  auto [exception, selector] = loadExceptionSlots(loc);
  auto catchesAll = false;
  for (auto handler : ListView{handlers}) {
    auto declaration =
        ast_cast<TypeExceptionDeclarationAST>(handler->exceptionDeclaration);
    auto handlerBlock = newBlock();
    ir::BlockRef next;
    if (declaration) {
      next = newBlock();
      auto type = traits.remove_cvref(declaration->symbol->type());
      auto typeId = emitter_.exceptionTypeId(loc, typeInfoAddress(loc, type));
      auto matches =
          emitter_.compareInt(loc, ir::IntPredicate::Equal, selector, typeId);
      emitter_.condBranch(loc, matches, handlerBlock, next);
    } else {
      catchesAll = true;
      branch(loc, handlerBlock);
    }
    emitter_.setInsertionBlock(handlerBlock);
    auto beginCatch = findOrCreateRuntimeFunction(loc, "__cxa_begin_catch",
                                                  {pointer}, {pointer});
    std::vector<ir::ValueRef> arguments{exception};
    std::vector<ir::TypeRef> results{pointer};
    auto object = emitter_
                      .call(loc, {.callee = functionName(beginCatch),
                                  .arguments = arguments,
                                  .results = results})
                      .front();
    pushCleanup();
    auto endCatch = findOrCreateRuntimeFunction(loc, "__cxa_end_catch", {}, {});
    auto mayDestroyClassObject =
        !declaration || traits.is_class_or_union(
                            traits.remove_cvref(declaration->symbol->type()));
    pushCleanupEntry(
        cleanupStack_.back(),
        {.address = object,
         .destructor = {.runtimeFunction = endCatch,
                        .potentiallyThrowing = mayDestroyClassObject}});
    if (declaration && declaration->symbol) {
      auto symbol = declaration->symbol;
      auto type = traits.remove_reference(symbol->type());
      auto local = findOrCreateLocal(symbol).value();
      if (traits.is_reference(symbol->type())) {
        auto address = object;
        if (traits.is_pointer(type) && traits.is_const(type)) {
          address = newTemp(type, loc);
          emitter_.store(loc, object, address, getAlignment(type));
        } else if (traits.is_pointer(type)) {
          auto size = emitter_.constantInt(
              loc, convertType(control()->getSizeType()),
              control()->memoryLayout()->unwindExceptionSize());
          address = emitter_.pointerAdd(loc, pointer, exception, size);
        }
        emitter_.store(loc, address, local, getAlignment(symbol->type()));
      } else if (traits.is_class_or_union(type)) {
        locals_.insert_or_assign(declaration->exceptionObject, object);
        emitTerminateOnException(
            [&] {
              if (auto constructor = symbol->constructor()) {
                (void)emitCtorCall(
                    loc, constructor, local,
                    constructorArguments(
                        declaration->exceptionObject->initializer()),
                    true);
              } else {
                (void)emitPrvalueInto(
                    local, type, declaration->exceptionObject->initializer(),
                    loc);
              }
            },
            loc);
        addArrayCleanup(local, type);
      } else {
        auto value = object;
        if (!traits.is_pointer(type))
          value =
              emitter_.load(loc, convertType(type), object, getAlignment(type));
        emitter_.store(loc, value, local, getAlignment(type));
      }
    }
    statement(handler->statement);
    if (rethrowOnFallthrough && !currentBlockMightHaveTerminator()) {
      auto rethrow = ThrowExpressionAST::create(unit_->arena());
      rethrow->throwLoc = loc;
      emitThrow(rethrow);
    }
    popCleanup(loc);
    branch(loc, merge);
    if (next) emitter_.setInsertionBlock(next);
  }
  if (!catchesAll) branch(loc, unwindDestination(loc));
  emitter_.setInsertionBlock(merge);
}

}  // namespace cxx
