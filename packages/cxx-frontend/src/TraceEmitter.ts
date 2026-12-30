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

import {
  type BinaryOp,
  type CastKind,
  type FloatKind,
  type FloatPredicate,
  type InitializerKind,
  type InlineKind,
  type InsertionPointKind,
  type IntPredicate,
  type Linkage,
  type TypeKind,
  type UnaryOp,
  type TodoKind,
  type Access,
  type AtomicAccess,
  type AtomicOperation,
  type BlockRef,
  type CallInfo,
  type CleanupAction,
  type CleanupRegionRef,
  type CleanupTarget,
  type CompareExchangeAccess,
  type EmitterDelegate,
  type DebugEmitterDelegate,
  type DebugTypeRef,
  type DebugScopeRef,
  type DebugCompileUnitInfo,
  type DebugLocation,
  type DebugBasicTypeInfo,
  type DebugDerivedTypeInfo,
  type DebugCompositeTypeInfo,
  type DebugArrayTypeInfo,
  type DebugFunctionInfo,
  type DebugVariableInfo,
  type FunctionInfo,
  type FunctionRef,
  type GlobalInfo,
  type InlineAsmInfo,
  type GlobalRef,
  type Initializer,
  type InsertionPoint,
  type InsertionPointRef,
  type MemoryBarrierInfo,
  type MemoryRegions,
  type MemoryScope,
  type ModuleInfo,
  type ModuleRef,
  type ParameterAbi,
  type TokenIndex,
  type TypeRef,
  type ValueRef,
  type VTableInfo,
} from "./Emitter.js";

const INLINE_KIND_TEXT: Record<InlineKind, string> = {
  Default: "",
  NoInline: " noinline",
  InlineHint: " inlinehint",
  AlwaysInline: " alwaysinline",
};

const FLOAT_WIDTH: Record<FloatKind, number> = {
  Half: 16,
  Single: 32,
  Double: 64,
  X87DoubleExtended: 80,
  Quad: 128,
};

interface TypeInfo {
  text: string;
  kind: TypeKind;
  width?: number;
  element?: TypeRef;
  addressSpace?: number | undefined;
  parameters?: TypeRef[];
  results?: TypeRef[];
  members?: TypeRef[];
}

interface ValueInfo {
  type: TypeRef;
  isZero?: boolean;
}

interface BlockInfo {
  owner: FunctionRef;
  parameters: ValueRef[];
  terminated: boolean;
  opened: boolean;
}

interface FunctionBodyScope {
  function: FunctionRef;
  valueMark: ValueRef;
  blockMark: BlockRef;
}

interface FunctionRecord {
  name: string;
  parameters: TypeRef[];
  results: TypeRef[];
  hasBody: boolean;
  linkage: Linkage;
}

interface GlobalRecord {
  name: string;
  linkage: Linkage;
}

/** @category Tracing */
export type TraceDebugType =
  | { kind: "Basic"; info: DebugBasicTypeInfo }
  | { kind: "Derived"; info: DebugDerivedTypeInfo }
  | { kind: "Composite"; info: DebugCompositeTypeInfo }
  | { kind: "Array"; info: DebugArrayTypeInfo }
  | { kind: "Subroutine"; info: { types: readonly DebugTypeRef[] } };

/** @category Tracing */
export type TraceDebugScope =
  | { kind: "CompileUnit"; info: DebugCompileUnitInfo }
  | { kind: "File"; info: { file: string } }
  | { kind: "Block"; info: { parent: DebugScopeRef; location: DebugLocation } }
  | { kind: "Type"; info: { type: DebugTypeRef } }
  | {
      kind: "Function";
      info: DebugFunctionInfo & { function: FunctionRef; loc: TokenIndex };
    };

/** @category Tracing */
export class TraceDebugEmitter implements DebugEmitterDelegate {
  #nextType = 1;
  #nextScope = 1;
  #types = new Map<DebugTypeRef, TraceDebugType>();
  #scopes = new Map<DebugScopeRef, TraceDebugScope>();
  #typeScopes = new Map<DebugTypeRef, DebugScopeRef>();
  #variables = new Map<ValueRef, DebugVariableInfo>();
  readonly #emit: (text: string) => void;

  constructor(emit: (text: string) => void) {
    this.#emit = emit;
  }

  get types(): ReadonlyMap<DebugTypeRef, TraceDebugType> {
    return this.#types;
  }
  get scopes(): ReadonlyMap<DebugScopeRef, TraceDebugScope> {
    return this.#scopes;
  }
  get variables(): ReadonlyMap<ValueRef, DebugVariableInfo> {
    return this.#variables;
  }

  #defineType(record: TraceDebugType): DebugTypeRef {
    const ref = this.#nextType++;
    this.#types.set(ref, record);
    this.#emit(
      `!dt${ref} = debug.${record.kind} ${JSON.stringify(record.info)}`,
    );
    return ref;
  }

  #defineScope(record: TraceDebugScope): DebugScopeRef {
    const ref = this.#nextScope++;
    this.#scopes.set(ref, record);
    this.#emit(
      `!ds${ref} = debug.${record.kind} ${JSON.stringify(record.info)}`,
    );
    return ref;
  }

  compileUnit(info: DebugCompileUnitInfo): DebugScopeRef {
    return this.#defineScope({ kind: "CompileUnit", info });
  }

  fileScope(file: string): DebugScopeRef {
    return this.#defineScope({ kind: "File", info: { file } });
  }

  lexicalBlock(parent: DebugScopeRef, location: DebugLocation): DebugScopeRef {
    return this.#defineScope({ kind: "Block", info: { parent, location } });
  }

  typeScope(type: DebugTypeRef): DebugScopeRef {
    if (this.#types.get(type)?.kind !== "Composite") return 0;
    const existing = this.#typeScopes.get(type);
    if (existing !== undefined) return existing;
    const scope = this.#defineScope({ kind: "Type", info: { type } });
    this.#typeScopes.set(type, scope);
    return scope;
  }

  basicType(info: DebugBasicTypeInfo): DebugTypeRef {
    return this.#defineType({ kind: "Basic", info });
  }

  derivedType(info: DebugDerivedTypeInfo): DebugTypeRef {
    return this.#defineType({ kind: "Derived", info });
  }

  compositeType(info: DebugCompositeTypeInfo): DebugTypeRef {
    return this.#defineType({ kind: "Composite", info });
  }

  arrayType(info: DebugArrayTypeInfo): DebugTypeRef {
    return this.#defineType({ kind: "Array", info });
  }

  subroutineType(types: readonly DebugTypeRef[]): DebugTypeRef {
    return this.#defineType({ kind: "Subroutine", info: { types } });
  }

  defineFunction(
    function_: FunctionRef,
    loc: TokenIndex,
    info: DebugFunctionInfo,
  ): DebugScopeRef {
    return this.#defineScope({
      kind: "Function",
      info: { ...info, function: function_, loc },
    });
  }

  localVariable(address: ValueRef, info: DebugVariableInfo): void {
    this.#variables.set(address, info);
    this.#emit(`debug.local %${address} ${JSON.stringify(info)}`);
  }
}

/** @category Tracing */
export class TraceEmitter implements EmitterDelegate {
  readonly debug = new TraceDebugEmitter((text) => this.#emitTop(text));
  #lines: string[] = [];

  #nextType = 1;
  #nextValue = 1;
  #nextBlock = 1;
  #nextFunction = 1;
  #nextGlobal = 1;
  #nextModule = 1;
  #nextPoint = 1;
  #nextRegion = 1;

  #internedTypes = new Map<string, TypeRef>();
  #types = new Map<TypeRef, TypeInfo>();
  #values = new Map<ValueRef, ValueInfo>();
  #blocks = new Map<BlockRef, BlockInfo>();
  #functions = new Map<FunctionRef, FunctionRecord>();
  #functionsByName = new Map<string, FunctionRef>();
  #globals = new Map<GlobalRef, GlobalRecord>();
  #globalsByName = new Map<string, GlobalRef>();
  #points = new Map<InsertionPointRef, BlockRef>();

  #functionBodies: FunctionBodyScope[] = [];
  #insertionBlock: BlockRef = 0;
  #currentFunction: FunctionRef = 0;

  get trace(): string {
    return this.#lines.join("\n");
  }

  get liveHandles(): { values: number; blocks: number } {
    return { values: this.#values.size, blocks: this.#blocks.size };
  }

  beginFunctionBody(function_: FunctionRef): void {
    this.#functionBodies.push({
      function: function_,
      valueMark: this.#nextValue,
      blockMark: this.#nextBlock,
    });
  }

  endFunctionBody(function_: FunctionRef): void {
    const scope = this.#functionBodies.pop();
    if (!scope || scope.function !== function_)
      throw new Error("unbalanced function body scope");

    for (let value = scope.valueMark; value < this.#nextValue; ++value)
      this.#values.delete(value);

    for (let block = scope.blockMark; block < this.#nextBlock; ++block)
      this.#blocks.delete(block);
  }

  #emit(text: string): void {
    this.#lines.push((this.#insertionBlock ? "  " : "") + text);
  }

  #emitTop(text: string): void {
    this.#lines.push(text);
  }

  #typeText(ref: TypeRef): string {
    return this.#types.get(ref)?.text ?? "?";
  }

  #abiText(abi: ParameterAbi): string {
    switch (abi.kind) {
      case "Default":
        return "";
      case "ZeroExtend":
        return "zeroext";
      case "SignExtend":
        return "signext";
      case "StructReturn":
      case "ByValue":
        return (
          `${abi.kind === "StructReturn" ? "sret" : "byval"}(${this.#typeText(abi.indirectType)})` +
          (abi.alignment ? ` align(${abi.alignment})` : "")
        );
    }
  }

  #signatureAbiText(info: Pick<CallInfo, "parameters" | "resultAbi">): string {
    const parameters = info.parameters.map((abi) => this.#abiText(abi));
    const result = this.#abiText(info.resultAbi);
    const argumentsText = parameters.some(Boolean)
      ? ` args_abi(${parameters.map((text) => text || "default").join(", ")})`
      : "";
    return argumentsText + (result ? ` result_abi(${result})` : "");
  }

  #intern(text: string, info: Omit<TypeInfo, "text">): TypeRef {
    const existing = this.#internedTypes.get(text);
    if (existing !== undefined) return existing;
    const ref = this.#nextType++;
    this.#internedTypes.set(text, ref);
    this.#types.set(ref, { text, ...info });
    return ref;
  }

  #define(type: TypeRef, text: string): ValueRef {
    return this.#defineResults([type], text)[0]!;
  }

  #defineResults(types: readonly TypeRef[], text: string): ValueRef[] {
    const results = types.map((type) => {
      const ref = this.#nextValue++;
      this.#values.set(ref, { type });
      return ref;
    });
    if (!results.length) {
      this.#emit(text);
      return results;
    }
    const resultTypes = types.map((type) => this.#typeText(type));
    const signature =
      resultTypes.length === 1 ? resultTypes[0] : `(${resultTypes.join(", ")})`;
    this.#emit(`${this.#valueList(results)} = ${text} : ${signature}`);
    return results;
  }

  #terminate(text: string): void {
    this.#emit(text);
    const block = this.#blocks.get(this.#insertionBlock);
    if (block) block.terminated = true;
  }

  #valueList(values: readonly ValueRef[]): string {
    return values.map((value) => `%${value}`).join(", ");
  }

  beginModule(info: ModuleInfo): ModuleRef {
    const ref = this.#nextModule++;
    this.#emitTop(
      `module "${info.name}"` +
        (info.sourceFile ? ` source "${info.sourceFile}"` : "") +
        (info.targetTriple ? ` triple "${info.targetTriple}"` : "") +
        (info.dataLayout ? ` layout "${info.dataLayout}"` : "") +
        (info.relocationModel ? ` reloc ${info.relocationModel}` : "") +
        (info.picLevel ? ` pic ${info.picLevel}` : "") +
        (info.pieLevel ? ` pie ${info.pieLevel}` : ""),
    );
    return ref;
  }

  endModule(): void {
    this.#emitTop("endmodule");
  }

  voidType(): TypeRef {
    return this.#intern("void", { kind: "Void" });
  }

  unresolvedType(): TypeRef {
    return this.#intern("unresolved", { kind: "Unresolved" });
  }

  integerType(bits: number): TypeRef {
    return this.#intern(`i${bits}`, { kind: "Integer", width: bits });
  }

  floatingType(kind: FloatKind): TypeRef {
    const width = FLOAT_WIDTH[kind];
    return this.#intern(`f${width}`, { kind: "Floating", width });
  }

  pointerType(elementType: TypeRef, addressSpace?: number): TypeRef {
    const annotation = addressSpace === undefined ? "" : `, ${addressSpace}`;
    return this.#intern(`ptr<${this.#typeText(elementType)}${annotation}>`, {
      kind: "Pointer",
      element: elementType,
      addressSpace,
    });
  }

  arrayType(elementType: TypeRef, size: number): TypeRef {
    return this.#intern(`[${size} x ${this.#typeText(elementType)}]`, {
      kind: "Array",
      element: elementType,
    });
  }

  rebindPointerType(pointerType: TypeRef, elementType: TypeRef): TypeRef {
    return this.pointerType(
      elementType,
      this.#types.get(pointerType)?.addressSpace,
    );
  }

  vectorType(elementType: TypeRef, elementCount: number): TypeRef {
    return this.#intern(`<${elementCount} x ${this.#typeText(elementType)}>`, {
      kind: "Vector",
      element: elementType,
    });
  }

  functionType(
    parameters: readonly TypeRef[],
    results: readonly TypeRef[],
    isVariadic: boolean,
  ): TypeRef {
    const inputs = parameters.map((type) => this.#typeText(type));
    if (isVariadic) inputs.push("...");
    const outputs = results.map((type) => this.#typeText(type));
    return this.#intern(`(${inputs.join(", ")}) -> (${outputs.join(", ")})`, {
      kind: "Function",
      parameters: [...parameters],
      results: [...results],
    });
  }

  declareClassType(name: string): TypeRef {
    return this.#intern(`!${name}`, { kind: "Class" });
  }

  defineClassType(
    classType: TypeRef,
    members: readonly TypeRef[],
    isPacked: boolean,
    alignment: number,
    padding: readonly number[],
  ): void {
    const info = this.#types.get(classType);
    if (info) info.members = [...members];
    this.#emit(
      `${this.#typeText(classType)} = ${isPacked ? "packed " : ""}` +
        `${alignment ? `align ${alignment} ` : ""}{ ` +
        members
          .map(
            (type, index) =>
              `${padding.includes(index) ? "padding " : ""}${this.#typeText(type)}`,
          )
          .join(", ") +
        " }",
    );
  }

  typeKind(type: TypeRef): TypeKind {
    return this.#types.get(type)?.kind ?? "Other";
  }

  scalarWidth(type: TypeRef): number {
    return this.#types.get(type)?.width ?? 0;
  }

  elementType(type: TypeRef): TypeRef {
    return this.#types.get(type)?.element ?? 0;
  }

  typeOf(value: ValueRef): TypeRef {
    return this.#values.get(value)?.type ?? 0;
  }

  #initializerText(value: Initializer): string {
    switch (value.kind) {
      case "Integer":
        return String(value.integer);
      case "Floating":
        return String(value.floating);
      case "FloatingBits":
        return `float_bits(0x${value.integer.toString(16)})`;
      case "Bytes":
        return JSON.stringify(String.fromCharCode(...value.bytes));
      case "Aggregate":
        return `{ ${value.elements
          .map((element) => this.#initializerText(element))
          .join(", ")} }`;
      case "Vector":
        return `< ${value.elements
          .map((element) => this.#initializerText(element))
          .join(", ")} >`;
      case "Null":
        return "null";
      case "Zero":
        return "zeroinitializer";
      case "ScalarZero":
        return "0";
      case "Undef":
        return "undef";
      case "SignalingNaN":
        return "snan";
      default:
        return "none";
    }
  }

  #isZeroInitializer(value: Initializer): boolean {
    switch (value.kind) {
      case "Integer":
      case "FloatingBits":
        return value.integer === 0n;
      case "Floating":
        return value.floating === 0;
      case "Null":
      case "Zero":
      case "ScalarZero":
        return true;
      default:
        return false;
    }
  }

  constant(loc: TokenIndex, type: TypeRef, value: Initializer): ValueRef {
    const ref = this.#define(type, `const ${this.#initializerText(value)}`);
    this.#values.get(ref)!.isZero = this.#isZeroInitializer(value);
    return ref;
  }

  isZeroConstant(value: ValueRef): boolean {
    return this.#values.get(value)?.isZero ?? false;
  }

  unaryOp(
    loc: TokenIndex,
    op: UnaryOp,
    type: TypeRef,
    value: ValueRef,
  ): ValueRef {
    return this.#define(type, `${op} %${value}`);
  }

  binaryOp(
    loc: TokenIndex,
    op: BinaryOp,
    lhs: ValueRef,
    rhs: ValueRef,
  ): ValueRef {
    return this.#define(this.typeOf(lhs), `${op} %${lhs}, %${rhs}`);
  }

  compareInt(
    loc: TokenIndex,
    predicate: IntPredicate,
    lhs: ValueRef,
    rhs: ValueRef,
  ): ValueRef {
    return this.#define(
      this.integerType(1),
      `icmp.${predicate} %${lhs}, %${rhs}`,
    );
  }

  compareFloat(
    loc: TokenIndex,
    predicate: FloatPredicate,
    lhs: ValueRef,
    rhs: ValueRef,
  ): ValueRef {
    return this.#define(
      this.integerType(1),
      `fcmp.${predicate} %${lhs}, %${rhs}`,
    );
  }

  select(
    loc: TokenIndex,
    condition: ValueRef,
    ifTrue: ValueRef,
    ifFalse: ValueRef,
  ): ValueRef {
    return this.#define(
      this.typeOf(ifTrue),
      `select %${condition}, %${ifTrue}, %${ifFalse}`,
    );
  }

  convert(
    loc: TokenIndex,
    kind: CastKind,
    value: ValueRef,
    type: TypeRef,
  ): ValueRef {
    return this.#define(type, `${kind} %${value}`);
  }

  vectorSplat(
    loc: TokenIndex,
    vectorType: TypeRef,
    scalar: ValueRef,
  ): ValueRef {
    return this.#define(vectorType, `splat %${scalar}`);
  }

  vectorFromElements(
    loc: TokenIndex,
    vectorType: TypeRef,
    elements: ValueRef[],
  ): ValueRef {
    const operands = elements.map((element) => `%${element}`).join(", ");
    return this.#define(vectorType, `vector [${operands}]`);
  }

  vectorExtract(
    loc: TokenIndex,
    elementType: TypeRef,
    vector: ValueRef,
    index: ValueRef,
    indexIsSigned: boolean,
  ): ValueRef {
    const extend = indexIsSigned ? "signed" : "unsigned";
    return this.#define(elementType, `extract %${vector}[%${index} ${extend}]`);
  }

  vectorShuffle(
    loc: TokenIndex,
    first: ValueRef,
    second: ValueRef,
    mask: number[],
  ): ValueRef {
    const lanes = mask.length;
    const element = this.elementType(this.typeOf(first));
    return this.#define(
      this.vectorType(element, lanes),
      `shuffle %${first}, %${second} [${mask.join(", ")}]`,
    );
  }

  vectorInsert(
    loc: TokenIndex,
    vector: ValueRef,
    element: ValueRef,
    index: ValueRef,
    indexIsSigned: boolean,
  ): ValueRef {
    const extend = indexIsSigned ? "signed" : "unsigned";
    return this.#define(
      this.typeOf(vector),
      `insert %${element}, %${vector}[%${index} ${extend}]`,
    );
  }

  todo(loc: TokenIndex, kind: TodoKind, message: string): ValueRef {
    return this.#define(
      this.unresolvedType(),
      `todo ${JSON.stringify(message)}`,
    );
  }

  allocate(
    loc: TokenIndex,
    pointerType: TypeRef,
    size: ValueRef,
    alignment: number,
  ): ValueRef {
    return this.#define(
      pointerType,
      `alloca${size ? ` %${size}` : ""} align ${alignment}`,
    );
  }

  #accessText(access: Access): string {
    const bitfield = access.bitfield
      ? ` bits [${access.bitfield.bitOffset}, ${access.bitfield.bitWidth}]`
      : "";
    const qualifier = access.isVolatile ? " volatile" : "";
    return `align ${access.alignment}${bitfield}${qualifier}`;
  }

  load(
    loc: TokenIndex,
    valueType: TypeRef,
    address: ValueRef,
    access: Access,
  ): ValueRef {
    return this.#define(
      valueType,
      `load %${address} ${this.#accessText(access)}` +
        (access.isSigned ? " signed" : ""),
    );
  }

  store(
    loc: TokenIndex,
    value: ValueRef,
    address: ValueRef,
    access: Access,
  ): void {
    this.#emit(`store %${value} -> %${address} ${this.#accessText(access)}`);
  }

  allocateWorkgroup(
    loc: TokenIndex,
    pointerType: TypeRef,
    alignment: number,
  ): ValueRef {
    return this.#define(pointerType, `workgroup.alloc align ${alignment}`);
  }

  #atomicText(access: AtomicAccess): string {
    const qualifier = access.isVolatile ? " volatile" : "";
    return `${access.order} ${access.scope}${qualifier}`;
  }

  atomicLoad(
    loc: TokenIndex,
    valueType: TypeRef,
    address: ValueRef,
    access: AtomicAccess,
  ): ValueRef {
    return this.#define(
      valueType,
      `atomic.load %${address} ${this.#atomicText(access)}`,
    );
  }

  atomicStore(
    loc: TokenIndex,
    value: ValueRef,
    address: ValueRef,
    access: AtomicAccess,
  ): void {
    this.#emit(
      `atomic.store %${value} -> %${address} ${this.#atomicText(access)}`,
    );
  }

  atomicReadModifyWrite(
    loc: TokenIndex,
    operation: AtomicOperation,
    value: ValueRef,
    address: ValueRef,
    access: AtomicAccess,
  ): ValueRef {
    return this.#define(
      this.typeOf(value),
      `atomic.${operation} %${value} -> %${address} ${this.#atomicText(access)}`,
    );
  }

  atomicCompareExchange(
    loc: TokenIndex,
    address: ValueRef,
    expected: ValueRef,
    desired: ValueRef,
    access: CompareExchangeAccess,
  ): ValueRef[] {
    const weak = access.isWeak ? " weak" : "";
    const qualifier = access.isVolatile ? " volatile" : "";
    const old = this.#define(
      this.typeOf(expected),
      `atomic.cmpxchg %${address}, %${expected}, %${desired} ` +
        `${access.success} ${access.failure} ${access.scope}${weak}${qualifier}`,
    );
    const exchanged = this.#define(
      this.integerType(1),
      `atomic.exchanged %${old}`,
    );
    return [old, exchanged];
  }

  #regionsText(regions: MemoryRegions): string {
    const names = [
      regions.storage ? "storage" : "",
      regions.workgroup ? "workgroup" : "",
    ].filter((name) => name);
    return names.length ? names.join(", ") : "none";
  }

  memoryBarrier(loc: TokenIndex, barrier: MemoryBarrierInfo): void {
    this.#emit(
      `fence ${barrier.order} ${barrier.scope} ${this.#regionsText(barrier.regions)}`,
    );
  }

  controlBarrier(
    loc: TokenIndex,
    executionScope: MemoryScope,
    barrier: MemoryBarrierInfo,
  ): void {
    this.#emit(
      `barrier ${executionScope} ${barrier.order} ${barrier.scope} ` +
        this.#regionsText(barrier.regions),
    );
  }

  memsetZero(
    loc: TokenIndex,
    address: ValueRef,
    size: number,
    alignment: number,
  ): void {
    this.#emit(`memset.zero %${address} size ${size} align ${alignment}`);
  }

  memcpy(
    loc: TokenIndex,
    destination: ValueRef,
    source: ValueRef,
    size: number,
  ): void {
    this.#emit(`memcpy %${destination} <- %${source} size ${size}`);
  }

  zeroInitialize(
    loc: TokenIndex,
    address: ValueRef,
    objectType: TypeRef,
  ): void {
    this.#emit(`zero_init %${address} : ${this.#typeText(objectType)}`);
  }

  copyObject(
    loc: TokenIndex,
    destination: ValueRef,
    source: ValueRef,
    objectType: TypeRef,
  ): void {
    this.#emit(
      `copy %${destination} <- %${source} : ${this.#typeText(objectType)}`,
    );
  }

  pointerAdd(
    loc: TokenIndex,
    pointerType: TypeRef,
    base: ValueRef,
    offset: ValueRef,
  ): ValueRef {
    return this.#define(pointerType, `ptradd %${base}, %${offset}`);
  }

  pointerDiff(
    loc: TokenIndex,
    resultType: TypeRef,
    lhs: ValueRef,
    rhs: ValueRef,
  ): ValueRef {
    return this.#define(resultType, `ptrdiff %${lhs}, %${rhs}`);
  }

  subscript(
    loc: TokenIndex,
    pointerType: TypeRef,
    base: ValueRef,
    index: ValueRef,
  ): ValueRef {
    return this.#define(pointerType, `subscript %${base}[%${index}]`);
  }

  memberAddress(
    loc: TokenIndex,
    pointerType: TypeRef,
    base: ValueRef,
    index: number,
  ): ValueRef {
    return this.#define(pointerType, `member %${base}.${index}`);
  }

  extractValue(
    loc: TokenIndex,
    resultType: TypeRef,
    container: ValueRef,
    position: number,
  ): ValueRef {
    return this.#define(resultType, `extract %${container}[${position}]`);
  }

  insertValue(
    loc: TokenIndex,
    resultType: TypeRef,
    container: ValueRef,
    value: ValueRef,
    position: number,
  ): ValueRef {
    return this.#define(
      resultType,
      `insert %${container}[${position}] = %${value}`,
    );
  }

  addressOfSymbol(
    loc: TokenIndex,
    resultType: TypeRef,
    symbol: string,
  ): ValueRef {
    return this.#define(resultType, `addressof @${symbol}`);
  }

  call(loc: TokenIndex, info: CallInfo): ValueRef[] {
    const callee = info.callee ? `@${info.callee}` : `%${info.indirectCallee}`;
    const text =
      `${info.unwindDestination ? "invoke" : "call"}${info.callingConvention === "CxxFastTls" ? " cxx_fast_tlscc" : ""} ${callee}(${this.#valueList(info.arguments)})` +
      this.#signatureAbiText(info) +
      (info.unwindDestination
        ? ` to ^bb${info.normalDestination} unwind ^bb${info.unwindDestination}`
        : "");
    const results = this.#defineResults(info.results, text);
    if (info.unwindDestination) {
      const block = this.#blocks.get(this.#insertionBlock);
      if (block) block.terminated = true;
    }
    return results;
  }

  functionPersonality(function_: FunctionRef, personality: string): void {
    this.#emitTop(
      `personality @${this.#functions.get(function_)?.name} @${personality}`,
    );
  }

  landingPad(
    loc: TokenIndex,
    clauses: readonly ValueRef[],
    cleanup: boolean,
  ): ValueRef[] {
    const text = `landing_pad${cleanup ? " cleanup" : ""} (${this.#valueList(clauses)})`;
    return this.#defineResults(
      [this.pointerType(this.integerType(8)), this.integerType(32)],
      text,
    );
  }

  exceptionTypeId(loc: TokenIndex, typeInfo: ValueRef): ValueRef {
    return this.#define(this.integerType(32), `exception_typeid %${typeInfo}`);
  }

  resumeException(
    loc: TokenIndex,
    exception: ValueRef,
    selector: ValueRef,
  ): void {
    this.#terminate(`resume %${exception}, %${selector}`);
  }

  inlineAsmGoto(
    loc: TokenIndex,
    info: InlineAsmInfo,
    fallthrough: BlockRef,
    destinations: readonly BlockRef[],
  ): ValueRef {
    const text =
      `asm_goto ${JSON.stringify(info.asmString)}, ${JSON.stringify(info.constraints)}` +
      `(${this.#valueList(info.arguments)}) to ^bb${fallthrough} [${destinations.map((target) => `^bb${target}`).join(", ")}]`;
    if (!info.results.length) {
      this.#terminate(text);
      return 0;
    }
    let type = info.results[0]!;
    if (info.results.length > 1)
      type = this.#intern(
        `{${info.results.map((result) => this.#typeText(result)).join(", ")}}`,
        { kind: "Class", members: [...info.results] },
      );
    const result = this.#define(type, text);
    const block = this.#blocks.get(this.#insertionBlock);
    if (block) block.terminated = true;
    return result;
  }

  moduleAsm(loc: TokenIndex, assembly: string): void {
    this.#emit(`module_asm ${JSON.stringify(assembly)}`);
  }

  inlineAsm(loc: TokenIndex, info: InlineAsmInfo): ValueRef[] {
    const text =
      `inline_asm ${JSON.stringify(info.asmString)}, ` +
      `${JSON.stringify(info.constraints)}(${this.#valueList(info.arguments)})` +
      (info.hasSideEffects ? " sideeffect" : "") +
      ` elementtypes [${info.argumentElementTypes.map((type) => (type ? this.#typeText(type) : "none")).join(", ")}]`;
    return this.#defineResults(info.results, text);
  }

  ret(loc: TokenIndex, values: readonly ValueRef[]): void {
    this.#terminate(`return ${this.#valueList(values)}`.trimEnd());
  }

  unreachable(loc: TokenIndex): void {
    this.#terminate("unreachable");
  }

  createBlock(function_: FunctionRef): BlockRef {
    const owner = function_ || this.#currentFunction;
    const ref = this.#nextBlock++;
    this.#blocks.set(ref, {
      owner,
      parameters: [],
      terminated: false,
      opened: false,
    });
    const fn = this.#functions.get(owner);
    if (fn) fn.hasBody = true;
    return ref;
  }

  eraseBlock(block: BlockRef): void {
    this.#blocks.delete(block);
    if (this.#insertionBlock === block) this.#insertionBlock = 0;
  }

  insertionBlock(): BlockRef {
    return this.#insertionBlock;
  }

  #enterBlock(ref: BlockRef): void {
    this.#insertionBlock = ref;
    if (!ref) return;
    const block = this.#blocks.get(ref);
    if (!block) return;
    this.#currentFunction = block.owner;
    const parameters = block.parameters
      .map((value) => `%${value}: ${this.#typeText(this.typeOf(value))}`)
      .join(", ");
    this.#emitTop(
      `^bb${ref}${parameters ? `(${parameters})` : ""}:` +
        (block.opened ? " resumed" : ""),
    );
    block.opened = true;
  }

  setInsertionPoint(point: InsertionPoint): void {
    if (point.kind === "ModuleStart" || point.kind === "ModuleEnd") {
      this.#enterBlock(0);
      return;
    }
    this.#enterBlock(point.block);
  }

  saveInsertionPoint(): InsertionPointRef {
    const ref = this.#nextPoint++;
    this.#points.set(ref, this.#insertionBlock);
    return ref;
  }

  restoreInsertionPoint(point: InsertionPointRef): void {
    const block = this.#points.get(point) ?? 0;
    this.#points.delete(point);
    this.#enterBlock(block);
  }

  hasTerminator(block: BlockRef): boolean {
    return this.#blocks.get(block)?.terminated ?? false;
  }

  addBlockParameter(block: BlockRef, type: TypeRef, loc: TokenIndex): ValueRef {
    const ref = this.#nextValue++;
    this.#values.set(ref, { type });
    this.#blocks.get(block)?.parameters.push(ref);
    return ref;
  }

  blockParameter(block: BlockRef, index: number): ValueRef {
    return this.#blocks.get(block)?.parameters[index] ?? 0;
  }

  blockParameterCount(block: BlockRef): number {
    return this.#blocks.get(block)?.parameters.length ?? 0;
  }

  branch(
    loc: TokenIndex,
    target: BlockRef,
    operands: readonly ValueRef[],
  ): void {
    this.#terminate(
      `br ^bb${target}` +
        (operands.length ? `(${this.#valueList(operands)})` : ""),
    );
  }

  condBranch(
    loc: TokenIndex,
    condition: ValueRef,
    trueDest: BlockRef,
    falseDest: BlockRef,
  ): void {
    this.#terminate(`cond_br %${condition}, ^bb${trueDest}, ^bb${falseDest}`);
  }

  switchBranch(
    loc: TokenIndex,
    flag: ValueRef,
    defaultDest: BlockRef,
    caseValues: readonly bigint[],
    caseDestinations: readonly BlockRef[],
  ): void {
    const cases = caseValues.map(
      (value, index) => `${value}: ^bb${caseDestinations[index]}`,
    );
    this.#terminate(
      `switch %${flag}, default ^bb${defaultDest} [${cases.join(", ")}]`,
    );
  }

  defineLabel(loc: TokenIndex, name: string, cleanupDepth: number): void {
    this.#emit(`label ${name} depth ${cleanupDepth}`);
  }

  #cleanupText(cleanups: readonly CleanupAction[]): string {
    if (!cleanups.length) return "";
    const actions = cleanups.map(
      (action) =>
        `%${action.address} ~@${action.destructor} depth ${action.depth}` +
        (action.elementCount > 1 ? ` count ${action.elementCount}` : "") +
        (action.initializedCount
          ? ` initialized %${action.initializedCount}`
          : "") +
        (action.activeFlag ? ` if %${action.activeFlag}` : ""),
    );
    return ` cleanups [${actions.join(", ")}]`;
  }

  branchWithCleanups(
    loc: TokenIndex,
    target: CleanupTarget,
    cleanups: readonly CleanupAction[],
  ): void {
    const destination = target.label ? target.label : `^bb${target.block}`;
    this.#terminate(`br ${destination}${this.#cleanupText(cleanups)}`);
  }

  indirectGoto(loc: TokenIndex, target: ValueRef): void {
    this.#terminate(`indirect_br %${target}`);
  }

  labelAddress(
    loc: TokenIndex,
    type: TypeRef,
    name: string,
    function_: FunctionRef,
  ): ValueRef {
    return this.#define(type, `labeladdr ${name} in @${function_}`);
  }

  resolveFunctionControlFlow(function_: FunctionRef): void {
    this.#emitTop(
      `resolve @${this.#functions.get(function_)?.name ?? function_}`,
    );
  }

  beginCleanupRegion(): CleanupRegionRef {
    return this.#nextRegion++;
  }

  endCleanupRegion(region: CleanupRegionRef): void {}

  activateConditionalCleanup(
    address: ValueRef,
    entry: BlockRef,
    region: CleanupRegionRef,
  ): ValueRef {
    return this.#define(
      this.pointerType(this.integerType(1)),
      `cleanup.flag %${address}`,
    );
  }

  declareFunction(loc: TokenIndex, info: FunctionInfo): FunctionRef {
    const existing = this.#functionsByName.get(info.name);
    if (existing !== undefined) return existing;
    const ref = this.#nextFunction++;
    const type = this.#types.get(info.type);
    this.#functions.set(ref, {
      name: info.name,
      parameters: type?.parameters ?? [],
      results: type?.results ?? [],
      hasBody: false,
      linkage: info.linkage,
    });
    this.#functionsByName.set(info.name, ref);
    this.#emitTop(
      `func @${info.name} : ${this.#typeText(info.type)} ` +
        `${info.linkage}` +
        (info.callingConvention === "CxxFastTls" ? " cxx_fast_tlscc" : "") +
        (info.aliasee ? ` aliasee @${info.aliasee}` : "") +
        (info.importModule ? ` import_module "${info.importModule}"` : "") +
        (info.importName ? ` import_name "${info.importName}"` : "") +
        (info.exportName ? ` export_name "${info.exportName}"` : "") +
        (info.section ? ` section ${JSON.stringify(info.section)}` : "") +
        (info.comdat ? ` comdat ${JSON.stringify(info.comdat)}` : "") +
        (info.isUsed ? " used" : "") +
        INLINE_KIND_TEXT[info.inlineKind] +
        this.#signatureAbiText(info),
    );
    return ref;
  }

  findFunction(name: string): FunctionRef {
    return this.#functionsByName.get(name) ?? 0;
  }

  setFunctionAliasee(function_: FunctionRef, aliasee: string): void {
    const name = this.#functions.get(function_)?.name;
    if (name === undefined) return;
    this.#emitTop(`func @${name} aliasee @${aliasee}`);
  }

  functionHasBody(function_: FunctionRef): boolean {
    return this.#functions.get(function_)?.hasBody ?? false;
  }

  functionParameterTypes(function_: FunctionRef): TypeRef[] {
    return [...(this.#functions.get(function_)?.parameters ?? [])];
  }

  functionResultTypes(function_: FunctionRef): TypeRef[] {
    return [...(this.#functions.get(function_)?.results ?? [])];
  }

  declareGlobal(loc: TokenIndex, info: GlobalInfo): GlobalRef {
    const existing = this.#globalsByName.get(info.name);
    if (existing !== undefined) return existing;
    const ref = this.#nextGlobal++;
    this.#globals.set(ref, { name: info.name, linkage: info.linkage });
    this.#globalsByName.set(info.name, ref);
    this.#emitTop(
      `global @${info.name} : ${this.#typeText(info.type)} ` +
        `${info.linkage}${info.isConstant ? " const" : ""}` +
        `${info.isUsed ? " used" : ""}` +
        `${info.isThreadLocal ? " thread_local" : ""}` +
        (info.section ? ` section ${JSON.stringify(info.section)}` : "") +
        (info.addressSpace === undefined
          ? ""
          : ` address_space(${info.addressSpace})`) +
        ` = ${this.#initializerText(info.initializer)}`,
    );
    return ref;
  }

  findGlobal(name: string): GlobalRef {
    return this.#globalsByName.get(name) ?? 0;
  }

  globalLinkage(global: GlobalRef): Linkage {
    return this.#globals.get(global)?.linkage ?? "External";
  }

  symbolExists(name: string): boolean {
    return this.#functionsByName.has(name) || this.#globalsByName.has(name);
  }

  beginGlobalInitializer(global: GlobalRef): void {
    this.#emit(`init @${this.#globals.get(global)?.name ?? global}`);
  }

  globalConstructor(
    loc: TokenIndex,
    function_: FunctionRef,
    priority = 65535,
  ): void {
    this.#emit(`global_ctor @${function_} priority ${priority}`);
  }

  globalDestructor(
    loc: TokenIndex,
    function_: FunctionRef,
    priority = 65535,
  ): void {
    this.#emit(`global_dtor @${function_} priority ${priority}`);
  }

  defineVTable(loc: TokenIndex, info: VTableInfo): void {
    this.#emitTop(
      `vtable @${info.name} typeinfo @${info.typeInfo} ` +
        `${info.linkage} tables ${info.tables.length}`,
    );
    for (const table of info.tables) {
      const slots = table.slots.map((slot) => (slot ? `@${slot}` : "null"));
      this.#emitTop(
        `  offset_to_top ${table.offsetToTop} slots [${slots.join(", ")}]`,
      );
    }
  }
}
