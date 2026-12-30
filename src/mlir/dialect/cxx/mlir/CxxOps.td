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

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/DataLayoutInterfaces.td"
include "mlir/Interfaces/MemorySlotInterfaces.td"

def Cxx_Dialect : Dialect {
  let name = "cxx";
  let cppNamespace = "mlir::cxx";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::cf::ControlFlowDialect", "mlir::DLTIDialect", "mlir::LLVM::LLVMDialect", "mlir::ptr::PtrDialect", "mlir::vector::VectorDialect"];
}

class Cxx_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Cxx_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

class Cxx_Op<string mnemonic, list<Trait> traits = []>
    : Op<Cxx_Dialect, mnemonic, traits> {}

class Cxx_SymbolOp<string mnemonic, list<Trait> traits = []>
    : Cxx_Op<mnemonic, !listconcat(traits, [Symbol])> {
  code symbolAccessors = [{
    [[nodiscard]] auto getNameAttr() -> StringAttr { return getSymNameAttr(); }
    [[nodiscard]] auto getVisibility() -> SymbolTable::Visibility {
      auto visibility = (*this)->template getAttrOfType<StringAttr>("sym_visibility");
      if (!visibility || visibility.getValue() == "public")
        return SymbolTable::Visibility::Public;
      if (visibility.getValue() == "private")
        return SymbolTable::Visibility::Private;
      assert(visibility.getValue() == "nested");
      return SymbolTable::Visibility::Nested;
    }
    void setVisibility(SymbolTable::Visibility visibility) {
      if (visibility == SymbolTable::Visibility::Public) {
        (*this)->removeAttr("sym_visibility");
        return;
      }
      auto spelling = visibility == SymbolTable::Visibility::Private
                          ? "private" : "nested";
      (*this)->setAttr("sym_visibility", StringAttr::get(getContext(), spelling));
    }
  }];
  let extraClassDeclaration = symbolAccessors;
}

// enums
class Cxx_I32EnumAttr<string name, string summary, list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, summary, cases> {
  let cppNamespace = "mlir::cxx";
  let genSpecializedAttr = 0;
}

class Cxx_EnumAttr<EnumInfo info, string mnemonic>
    : EnumAttr<Cxx_Dialect, info, mnemonic> {
  let storageClass = "EnumAttrStorage<" # info.cppNamespace # "::" # info.className # ">";
  let genStorageClass = 0;
  let extraClassDefinition = "[[nodiscard]] auto $cppClass::getValue() const -> " # info.cppType #
                            " { return getImpl()->value; }";
  let assemblyFormat = "`<` $value `>`";
}

def Cxx_InlineKindEnum : Cxx_I32EnumAttr<"InlineKind", "inlineKind", [
  I32EnumAttrCase<"NoInline", 0, "no_inline">,
  I32EnumAttrCase<"InlineHint", 1, "inline">,
  I32EnumAttrCase<"AlwaysInline", 2, "always_inline">
]>;

def Cxx_InlineKind : Cxx_EnumAttr<Cxx_InlineKindEnum, "inline_kind">;

def Cxx_LinkageKindEnum : Cxx_I32EnumAttr<"LinkageKind", "linkageKind", [
  I32EnumAttrCase<"External", 0, "external">,
  I32EnumAttrCase<"Internal", 1, "internal">,
  I32EnumAttrCase<"LinkOnceODR", 2, "linkonce_odr">,
  I32EnumAttrCase<"WeakODR", 3, "weak_odr">,
  I32EnumAttrCase<"AvailableExternally", 4, "available_externally">,
  I32EnumAttrCase<"Appending", 5, "appending">,
  I32EnumAttrCase<"Weak", 6, "weak">,
  I32EnumAttrCase<"ExternalWeak", 7, "extern_weak">
]>;

def Cxx_LinkageKind : Cxx_EnumAttr<Cxx_LinkageKindEnum, "linkage_kind">;

def Cxx_VisibilityEnum : Cxx_I32EnumAttr<"Visibility", "visibility", [
  I32EnumAttrCase<"Default", 0, "default">,
  I32EnumAttrCase<"Hidden", 1, "hidden">,
  I32EnumAttrCase<"Protected", 2, "protected">
]>;

def Cxx_Visibility : Cxx_EnumAttr<Cxx_VisibilityEnum, "visibility">;

def Cxx_CallingConventionEnum : Cxx_I32EnumAttr<"CallingConvention", "callingConvention", [
  I32EnumAttrCase<"C", 0, "c">,
  I32EnumAttrCase<"CxxFastTls", 17, "cxx_fast_tls">
]>;

def Cxx_CallingConvention : Cxx_EnumAttr<Cxx_CallingConventionEnum, "calling_convention">;

def Cxx_MemoryOrderEnum : Cxx_I32EnumAttr<"MemoryOrder", "atomic memory order", [
  I32EnumAttrCase<"Relaxed", 0, "relaxed">,
  I32EnumAttrCase<"Acquire", 1, "acquire">,
  I32EnumAttrCase<"Release", 2, "release">,
  I32EnumAttrCase<"AcquireRelease", 3, "acq_rel">,
  I32EnumAttrCase<"SequentiallyConsistent", 4, "seq_cst">
]>;

def Cxx_MemoryOrder : Cxx_EnumAttr<Cxx_MemoryOrderEnum, "memory_order">;

def Cxx_MemoryScopeEnum : Cxx_I32EnumAttr<"MemoryScope", "atomic memory scope", [
  I32EnumAttrCase<"System", 0, "system">,
  I32EnumAttrCase<"Device", 1, "device">,
  I32EnumAttrCase<"Workgroup", 2, "workgroup">,
  I32EnumAttrCase<"Subgroup", 3, "subgroup">,
  I32EnumAttrCase<"Invocation", 4, "invocation">
]>;

def Cxx_MemoryScope : Cxx_EnumAttr<Cxx_MemoryScopeEnum, "memory_scope">;

def Cxx_AtomicRMWKindEnum : Cxx_I32EnumAttr<"AtomicRMWKind", "atomic modification", [
  I32EnumAttrCase<"Exchange", 0, "exchange">,
  I32EnumAttrCase<"Add", 1, "add">,
  I32EnumAttrCase<"Sub", 2, "sub">,
  I32EnumAttrCase<"And", 3, "and">,
  I32EnumAttrCase<"Or", 4, "or">,
  I32EnumAttrCase<"Xor", 5, "xor">,
  I32EnumAttrCase<"Nand", 6, "nand">
]>;

def Cxx_AtomicRMWKind : Cxx_EnumAttr<Cxx_AtomicRMWKindEnum, "atomic_rmw_kind">;

def Cxx_MemoryRegionsEnum : I32BitEnumAttr<"MemoryRegions", "device memory regions", [
  I32BitEnumAttrCaseNone<"None", "none">,
  I32BitEnumAttrCaseBit<"Storage", 0, "storage">,
  I32BitEnumAttrCaseBit<"Workgroup", 1, "workgroup">
]> {
  let cppNamespace = "mlir::cxx";
  let genSpecializedAttr = 0;
  let separator = ", ";
}

def Cxx_MemoryRegions : EnumAttr<Cxx_Dialect, Cxx_MemoryRegionsEnum, "memory_regions"> {
  let assemblyFormat = "`<` $value `>`";
}

// types

def Cxx_ExprType : Cxx_Type<"Expr", "expr">;

def Cxx_VoidType : Cxx_Type<"Void", "void">;

def Cxx_PointerType : Cxx_Type<"Pointer", "ptr", [
    PtrLikeTypeInterface, MemRefElementTypeInterface,
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface, [
      "getPreferredAlignment", "getIndexBitwidth", "verifyEntries"]>]> {
  let parameters = (ins "Type":$elementType,
      OptionalParameter<"Attribute">:$addressSpace);

  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
  let skipDefaultBuilders = 1;
  let builders = [
    TypeBuilder<(ins "Type":$elementType,
        CArg<"Attribute", "{}">:$addressSpace), [{
      return $_get($_ctxt, elementType, addressSpace);
    }]>
  ];

  let extraClassDeclaration = [{
    [[nodiscard]] auto getMemorySpace() const -> Attribute;
    [[nodiscard]] auto hasPtrMetadata() const -> bool { return false; }
    [[nodiscard]] auto clonePtrWith(Attribute memorySpace,
        std::optional<Type> elementType) const -> FailureOr<PtrLikeTypeInterface>;
  }];
}

def Cxx_ArrayType : Cxx_Type<"Array", "array", [
    MemRefElementTypeInterface,
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface, [
      "getPreferredAlignment"]>]> {
  let parameters = (ins "Type":$elementType, "uint64_t":$size);

  let hasCustomAssemblyFormat = 1;
}

def Cxx_ClassType : Cxx_Type<"Class", "class", [MutableType,
    MemRefElementTypeInterface,
    DeclareTypeInterfaceMethods<DestructurableTypeInterface>,
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface, [
      "getPreferredAlignment"]>]> {

  let storageClass = "ClassTypeStorage";
  let genStorageClass = 0;

  let skipDefaultBuilders = 1;
  let hasCustomAssemblyFormat = 1;

  let parameters = (ins
    StringRefParameter<"class name", [{ "" }]>:$name,
    OptionalArrayRefParameter<"mlir::Type">:$body
  );

  let extraClassDeclaration = [{
    static auto getNamed(MLIRContext *context, StringRef name) -> ClassType;
    auto setBody(ArrayRef<Type> types, bool packed, uint64_t alignment,
                 ArrayRef<unsigned> padding = {}) -> LogicalResult;
    auto isPacked() const -> bool;
    [[nodiscard]] auto getAlignment() const -> uint64_t;
    [[nodiscard]] auto getPadding() const -> ArrayRef<unsigned>;
    [[nodiscard]] auto isPaddingElement(unsigned position) const -> bool;
  }];

}

def Cxx_FunctionType : Cxx_Type<"Function", "function"> {
  let parameters = (ins
      ArrayRefParameter<"mlir::Type">:$inputs
    , ArrayRefParameter<"mlir::Type">:$results
    , "bool":$variadic
  );

  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    auto clone(mlir::TypeRange inputs, mlir::TypeRange results) const -> FunctionType;
  }];
}

// ops

def Cxx_FuncOp : Cxx_SymbolOp<"func", [FunctionOpInterface, IsolatedFromAbove,
                               AutomaticAllocationScope]> {
  let arguments = (ins SymbolNameAttr:$sym_name,
      TypeAttrOf<Cxx_FunctionType>:$function_type,
      OptionalAttr<Cxx_LinkageKind>:$linkage_kind,
      OptionalAttr<Cxx_InlineKind>:$inline_kind,
      OptionalAttr<Cxx_Visibility>:$visibility_,
      OptionalAttr<StrAttr>:$aliasee,
      OptionalAttr<StrAttr>:$wasm_import_module,
      OptionalAttr<StrAttr>:$wasm_import_name,
      OptionalAttr<StrAttr>:$wasm_export_name,
      UnitAttr:$used,
      OptionalAttr<DictArrayAttr>:$arg_attrs,
      OptionalAttr<DictArrayAttr>:$res_attrs,
      OptionalAttr<StrAttr>:$section,
      OptionalAttr<StrAttr>:$comdat,
      OptionalAttr<Cxx_CallingConvention>:$calling_convention);

  let regions = (region AnyRegion:$body);

  let extraClassDeclaration = symbolAccessors # [{
    auto getArgumentTypes() -> ArrayRef<Type> { return getFunctionType().getInputs(); }
    auto getResultTypes() -> ArrayRef<Type> { return getFunctionType().getResults(); }
    auto getCallableRegion() -> Region* { return &getBody(); }
  }];

  let hasCustomAssemblyFormat = 1;
}

def Cxx_GlobalOp : Cxx_SymbolOp<"global", [IsolatedFromAbove]> {
  let arguments = (ins
      TypeAttrOf<AnyType>:$global_type
    , UnitAttr:$constant
    , SymbolNameAttr:$sym_name
    , OptionalAttr<AnyAttr>:$value
    , OptionalAttr<Cxx_LinkageKind>:$linkage_kind
    , OptionalAttr<I64Attr>:$alignment
    , UnitAttr:$used
    , UnitAttr:$thread_local_
    , OptionalAttr<StrAttr>:$section
    , OptionalAttr<I32Attr>:$address_space
    , OptionalAttr<Cxx_Visibility>:$visibility_
  );

  let regions = (region AnyRegion:$initializer);

  let hasCustomAssemblyFormat = 1;
}

def Cxx_GlobalCtorOp : Cxx_Op<"global_ctor"> {
  let summary = "run a function before main, in module order";

  let arguments = (ins FlatSymbolRefAttr:$ctor,
      DefaultValuedAttr<I32Attr, "65535">:$priority);

  let assemblyFormat = "$ctor prop-dict attr-dict";
}

def Cxx_GlobalDtorOp : Cxx_Op<"global_dtor"> {
  let summary = "run a function at normal program termination";

  let arguments = (ins FlatSymbolRefAttr:$dtor,
      DefaultValuedAttr<I32Attr, "65535">:$priority);

  let assemblyFormat = "$dtor prop-dict attr-dict";
}

def Cxx_VTableOp : Cxx_SymbolOp<"vtable"> {
  let summary = "one Itanium virtual table group";
  let description = [{
    A virtual table group is one object: the primary virtual table followed by
    the secondary virtual table of every base subobject that does not share the
    primary one, concatenated in base allocation order. Storage shape of each
    table (one pointer-sized word per entry):

      [offsets...] [offset_to_top] [type_info] [slots...]

    `offsets` holds each table's vcall and vbase offsets in memory order, and
    `offsets_to_top` one entry per table; all are byte offsets stored as
    pointer-sized integers; `type_info` names
    the `_ZTI` object for the class the group belongs to and is shared by every
    table, and is null when absent; each slot is either a function symbol or a
    unit attribute (a null slot). The lowering is purely mechanical -- every
    field's meaning is explicit here, it never guesses from attribute shapes.
  }];

  let arguments = (ins
      SymbolNameAttr:$sym_name
    , ArrayAttr:$offsets
    , I64ArrayAttr:$offsets_to_top
    , OptionalAttr<FlatSymbolRefAttr>:$type_info
    , ArrayAttr:$slots
    , OptionalAttr<Cxx_LinkageKind>:$linkage_kind
  );

  let hasCustomAssemblyFormat = 1;
}

def Cxx_ReturnOp : Cxx_Op<"return", [Pure, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$input);

  let assemblyFormat = "($input^ `:` type($input))? attr-dict";

  let builders = [OpBuilder<(ins), [{ build($_builder, $_state, {}); }]>];

  let extraClassDeclaration = [{
    bool hasOperand() { return getNumOperands() != 0; }
  }];
}

def Cxx_UnreachableOp : Cxx_Op<"unreachable", [Terminator]> {
  let assemblyFormat = "attr-dict";
}

def Cxx_CallOp : Cxx_Op<"call", [AttrSizedOperandSegments,
                                 DeclareOpInterfaceMethods<CallOpInterface>]> {
  let arguments = (ins
      OptionalAttr<FlatSymbolRefAttr>:$callee
    , Optional<Cxx_PointerType>:$callee_operand
    , Variadic<AnyType>:$inputs
    , OptionalAttr<TypeAttrOf<Cxx_FunctionType>>:$var_callee_type
    , OptionalAttr<DictArrayAttr>:$arg_attrs
    , OptionalAttr<DictArrayAttr>:$res_attrs
    , OptionalAttr<Cxx_CallingConvention>:$calling_convention
  );

  let results = (outs Variadic<AnyType>:$results);

  let assemblyFormat = [{
    ($callee^)?
    (`indirect` $callee_operand^ `:` type($callee_operand))?
    `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, results)
  }];

  let builders = [
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes,
                   "::mlir::FlatSymbolRefAttr":$callee,
                   "::mlir::ValueRange":$inputs), [{
      build($_builder, $_state, resultTypes, callee, ::mlir::Value{}, inputs,
            ::mlir::TypeAttr{}, ::mlir::ArrayAttr{}, ::mlir::ArrayAttr{},
            ::mlir::cxx::CallingConventionAttr{});
    }]>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes, "::llvm::StringRef":$callee,
                   "::mlir::ValueRange":$inputs), [{
      build($_builder, $_state, resultTypes,
            ::mlir::FlatSymbolRefAttr::get($_builder.getContext(), callee),
            inputs);
    }]>,
    OpBuilder<(ins "::mlir::TypeRange":$resultTypes, "::mlir::Value":$callee,
                   "::mlir::ValueRange":$inputs), [{
      build($_builder, $_state, resultTypes, ::mlir::FlatSymbolRefAttr{},
            callee, inputs, ::mlir::TypeAttr{}, ::mlir::ArrayAttr{},
            ::mlir::ArrayAttr{}, ::mlir::cxx::CallingConventionAttr{});
    }]>
  ];

  let hasVerifier = 1;
}

def Cxx_InvokeOp : Cxx_Op<"invoke", [AttrSizedOperandSegments, Terminator]> {
  let arguments = (ins OptionalAttr<FlatSymbolRefAttr>:$callee,
      Optional<Cxx_PointerType>:$callee_operand, Variadic<AnyType>:$inputs,
      OptionalAttr<TypeAttrOf<Cxx_FunctionType>>:$var_callee_type,
      OptionalAttr<DictArrayAttr>:$arg_attrs,
      OptionalAttr<DictArrayAttr>:$res_attrs,
      OptionalAttr<Cxx_CallingConvention>:$calling_convention);
  let results = (outs Variadic<AnyType>:$results);
  let successors = (successor AnySuccessor:$normal, AnySuccessor:$unwind);
  let assemblyFormat = [{
    ($callee^)? (`indirect` $callee_operand^ `:` type($callee_operand))?
    `(` $inputs `)` `to` $normal `unwind` $unwind prop-dict attr-dict
    `:` functional-type($inputs, results)
  }];
}

def Cxx_LandingPadOp : Cxx_Op<"landing_pad"> {
  let arguments = (ins Variadic<AnyType>:$clauses, UnitAttr:$cleanup);
  let results = (outs Cxx_PointerType:$exception, I32:$selector);
  let assemblyFormat = [{
    (`cleanup` $cleanup^)? `(` $clauses `)` attr-dict
    `:` functional-type($clauses, results)
  }];
}

def Cxx_ExceptionTypeIdOp : Cxx_Op<"exception_typeid"> {
  let arguments = (ins Cxx_PointerType:$type_info);
  let results = (outs I32:$result);
  let assemblyFormat = "$type_info attr-dict `:` type($type_info)";
}

def Cxx_ResumeOp : Cxx_Op<"resume", [Terminator]> {
  let arguments = (ins Cxx_PointerType:$exception, I32:$selector);
  let assemblyFormat = "$exception `,` $selector attr-dict `:` type($exception)";
}

def Cxx_ModuleAsmOp : Cxx_Op<"module_asm", [HasParent<"::mlir::ModuleOp">]> {
  let arguments = (ins StrAttr:$assembly);
  let assemblyFormat = "$assembly attr-dict";
}

def Cxx_InlineAsmOp : Cxx_Op<"inline_asm"> {
  let arguments = (ins
      Variadic<AnyType>:$inputs,
      StrAttr:$asm_string,
      StrAttr:$constraints,
      UnitAttr:$has_side_effects,
      ArrayAttr:$argument_element_types
  );
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = [{
    (`has_side_effects` $has_side_effects^)?
    $asm_string `,` $constraints `(` $inputs `)` prop-dict attr-dict
    `:` functional-type($inputs, results)
  }];
  let hasVerifier = 1;
}

def Cxx_AsmGotoOp : Cxx_Op<"asm_goto", [Terminator]> {
  let arguments = (ins Variadic<AnyType>:$inputs, StrAttr:$asm_string,
      StrAttr:$constraints, ArrayAttr:$argument_element_types);
  let results = (outs Optional<AnyType>:$result);
  let successors = (successor AnySuccessor:$fallthrough,
                              VariadicSuccessor<AnySuccessor>:$destinations);
  let assemblyFormat = [{
    $asm_string `,` $constraints `(` $inputs `)` `to` $fallthrough
    `[` $destinations `]` prop-dict attr-dict `:` functional-type($inputs, results)
  }];
  let hasVerifier = 1;
}

def Cxx_StorageRefOp : Cxx_Op<"storage_ref", [Pure]> {
  let arguments = (ins AnyMemRef:$storage);
  let results = (outs Cxx_PointerType:$result);
  let hasVerifier = 1;
  let hasCanonicalizer = 1;
  let assemblyFormat = "$storage attr-dict `:` type($storage) `to` type($result)";
}

def Cxx_BindReferencesOp : Cxx_Op<"bind_references", [Pure, AttrSizedOperandSegments]> {
  let arguments = (ins Optional<AnyMemRef>:$state, Variadic<Cxx_PointerType>:$fields);
  let results = (outs Cxx_PointerType:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$fields (`state` $state^ `:` type($state))? attr-dict `:` functional-type($fields, $result)";
}

def Cxx_AllocaOp : Cxx_Op<"alloca", [
    DeclareOpInterfaceMethods<PromotableAllocationOpInterface>,
    DeclareOpInterfaceMethods<DestructurableAllocationOpInterface>]> {
  let arguments = (ins I64Prop:$alignment);

  let results = (outs Res<Cxx_PointerType, "",
                          [MemAlloc<AutomaticAllocationScopeResource>]>:$result);

  let assemblyFormat = "attr-dict `:` type($result) `align` $alignment";
}

def Cxx_DynAllocaOp : Cxx_Op<"dyn_alloca"> {
  let arguments = (ins AnyInteger:$size, I64Prop:$alignment);

  let results = (outs Cxx_PointerType:$result);

  let assemblyFormat = "$size attr-dict `:` type($size) `->` type($result) `align` $alignment";
}

def Cxx_WorkgroupAllocOp : Cxx_Op<"workgroup_alloc"> {
  let arguments = (ins I64Prop:$alignment);
  let results = (outs Cxx_PointerType:$result);
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict `:` type($result) `align` $alignment";
}

def Cxx_LoadOp : Cxx_Op<"load", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<PromotableMemOpInterface>,
    DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
    DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>]> {
  let arguments = (ins Cxx_PointerType:$addr,
                       I64Prop:$alignment, UnitAttr:$volatile_);

  let results = (outs AnyType:$result);

  let assemblyFormat = "(`volatile` $volatile_^)? $addr attr-dict `:` type($addr) `->` type($result) `align` $alignment";
}

def Cxx_StoreOp : Cxx_Op<"store", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<PromotableMemOpInterface>,
    DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
    DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>]> {
  let arguments = (ins AnyType:$value, Cxx_PointerType:$addr,
                       I64Prop:$alignment, UnitAttr:$volatile_);

  let assemblyFormat = "(`volatile` $volatile_^)? $value `,` $addr attr-dict `:` type($value) `,` type($addr) `align` $alignment";

  let hasVerifier = 1;
}

def Cxx_AtomicLoadOp : Cxx_Op<"atomic.load", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Cxx_PointerType:$addr, Cxx_MemoryOrder:$ordering,
                       Cxx_MemoryScope:$scope, UnitAttr:$volatile_);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
  let assemblyFormat = "(`volatile` $volatile_^)? $addr $ordering $scope attr-dict `:` type($addr) `->` type($result)";
}

def Cxx_AtomicStoreOp : Cxx_Op<"atomic.store", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins AnyType:$value, Cxx_PointerType:$addr,
                       Cxx_MemoryOrder:$ordering, Cxx_MemoryScope:$scope,
                       UnitAttr:$volatile_);
  let hasVerifier = 1;
  let assemblyFormat = "(`volatile` $volatile_^)? $value `,` $addr $ordering $scope attr-dict `:` type($value) `,` type($addr)";
}

def Cxx_AtomicRMWOp : Cxx_Op<"atomic.rmw", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    AllTypesMatch<["value", "result"]>]> {
  let arguments = (ins Cxx_AtomicRMWKind:$kind, AnyType:$value,
                       Cxx_PointerType:$addr, Cxx_MemoryOrder:$ordering,
                       Cxx_MemoryScope:$scope, UnitAttr:$volatile_);
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
  let assemblyFormat = "(`volatile` $volatile_^)? $kind $value `,` $addr $ordering $scope attr-dict `:` type($value) `,` type($addr)";
}

def Cxx_AtomicCompareExchangeOp : Cxx_Op<"atomic.cmpxchg", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    AllTypesMatch<["expected", "desired", "old"]>]> {
  let arguments = (ins Cxx_PointerType:$addr, AnyType:$expected,
                       AnyType:$desired, Cxx_MemoryOrder:$success_order,
                       Cxx_MemoryOrder:$failure_order, Cxx_MemoryScope:$scope,
                       UnitAttr:$weak, UnitAttr:$volatile_);
  let results = (outs AnyType:$old, I1:$exchanged);
  let hasVerifier = 1;
  let assemblyFormat = "(`volatile` $volatile_^)? $addr `,` $expected `,` $desired $success_order $failure_order $scope (`weak` $weak^)? attr-dict `:` type($addr) `,` type($expected)";
}

def Cxx_AtomicFenceOp : Cxx_Op<"atomic.fence", [
    MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins Cxx_MemoryOrder:$ordering, Cxx_MemoryScope:$scope,
                       Cxx_MemoryRegions:$memory_regions);
  let hasVerifier = 1;
  let assemblyFormat = "$ordering $scope $memory_regions attr-dict";
}

def Cxx_ControlBarrierOp : Cxx_Op<"control_barrier", [
    MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins Cxx_MemoryScope:$execution_scope,
                       Cxx_MemoryScope:$memory_scope, Cxx_MemoryOrder:$ordering,
                       Cxx_MemoryRegions:$memory_regions);
  let hasVerifier = 1;
  let assemblyFormat = "$execution_scope $memory_scope $ordering $memory_regions attr-dict";
}

def Cxx_MemSetZeroOp : Cxx_Op<"memzero"> {
  let arguments = (ins Arg<Cxx_PointerType, "", [MemWrite]>:$addr,
                       I64Prop:$size,
                       DefaultValuedProp<I64Prop, "1">:$alignment);

  let assemblyFormat = "$addr attr-dict `:` type($addr) `size` $size (`align` $alignment^)?";
}

def Cxx_MemCpyOp : Cxx_Op<"memcpy"> {
  let arguments = (ins Arg<Cxx_PointerType, "", [MemWrite]>:$dest,
                       Arg<Cxx_PointerType, "", [MemRead]>:$src, I64Prop:$size);

  let assemblyFormat = "$dest `,` $src attr-dict `:` type($dest) `,` type($src) `size` $size";
}

def Cxx_ZeroInitOp : Cxx_Op<"zero_init"> {
  let arguments = (ins Arg<Cxx_PointerType, "", [MemWrite]>:$addr);

  let assemblyFormat = "$addr attr-dict `:` type($addr)";
}

def Cxx_CopyOp : Cxx_Op<"copy"> {
  let hasVerifier = 1;
  let arguments = (ins Arg<Cxx_PointerType, "", [MemWrite]>:$dest,
                       Arg<Cxx_PointerType, "", [MemRead]>:$src);

  let assemblyFormat = "$dest `,` $src attr-dict `:` type($dest) `,` type($src)";
}

def Cxx_SubscriptOp : Cxx_Op<"subscript", [Pure]> {
  let hasVerifier = 1;
  let arguments = (ins Cxx_PointerType:$base, AnyType:$index);

  let results = (outs Cxx_PointerType:$result);

  let assemblyFormat = "$base `[` $index `]` attr-dict `:` functional-type(operands, results)";
}

def Cxx_MemberOp : Cxx_Op<"member", [Pure,
    DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
    DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>]> {
  let hasVerifier = 1;
  let arguments = (ins Cxx_PointerType:$base, I32Prop:$member_index);

  let results = (outs Cxx_PointerType:$result);

  let assemblyFormat = "$base `[` $member_index `]` attr-dict `:` type($base) `->` type($result)";
}

def Cxx_PtrAddOp : Cxx_Op<"ptradd", [Pure]> {
  let hasVerifier = 1;
  let arguments = (ins Cxx_PointerType:$base, AnySignlessIntegerOrIndex:$offset);

  let results = (outs Cxx_PointerType:$result);

  let assemblyFormat = "$base `,` $offset attr-dict `:` functional-type(operands, results)";
}

def Cxx_PtrDiffOp : Cxx_Op<"ptrdiff", [Pure]> {
  let hasVerifier = 1;
  let arguments = (ins Cxx_PointerType:$lhs, Cxx_PointerType:$rhs);

  let results = (outs AnySignlessInteger:$result);

  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
}

def Cxx_AddressOfOp : Cxx_Op<"address_of", [Pure]> {
  let arguments = (ins FlatSymbolRefAttr:$sym_name);

  let results = (outs AnyType:$result);

  let assemblyFormat = "$sym_name attr-dict `:` type($result)";
}

def Cxx_NullPtrConstantOp : Cxx_Op<"constant.null", [
  Pure
]> {
  let arguments = (ins);

  let results = (outs Cxx_PointerType:$result);

  let assemblyFormat = "attr-dict `:` type($result)";
}

def Cxx_AggregateConstantOp : Cxx_Op<"constant.aggregate", [Pure]> {
  let arguments = (ins ArrayAttr:$value);

  let results = (outs AnyType:$result);

  let assemblyFormat = "$value attr-dict `:` type($result)";
}

def Cxx_ArrayToPointerOp : Cxx_Op<"array_to_ptr", [Pure]> {
  let hasVerifier = 1;
  let arguments = (ins Cxx_PointerType:$value);

  let results = (outs Cxx_PointerType:$result);

  let assemblyFormat = "$value attr-dict `:` type($value) `to` type($result)";
}

def Cxx_BitcastOp : Cxx_Op<"bitcast", [Pure]> {
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizer = 1;
  let arguments = (ins AnyType:$value);

  let results = (outs AnyType:$result);

  let assemblyFormat = "$value attr-dict `:` type($value) `to` type($result)";
}

def Cxx_AddressSpaceCastOp : Cxx_Op<"addrspace_cast", [Pure]> {
  let arguments = (ins Cxx_PointerType:$value);
  let results = (outs Cxx_PointerType:$result);
  let assemblyFormat = "$value attr-dict `:` type($value) `to` type($result)";
}

def Cxx_ZeroOp : Cxx_Op<"zero", [Pure]> {
  let results = (outs AnyType:$result);

  let assemblyFormat = "attr-dict `:` type($result)";
}

def Cxx_UndefOp : Cxx_Op<"undef", [Pure]> {
  let results = (outs AnyType:$result);

  let assemblyFormat = "attr-dict `:` type($result)";
}

def Cxx_ReshapeOp : Cxx_Op<"reshape", [Pure]> {
  let arguments = (ins AnyType:$value);
  let results = (outs AnyType:$result);

  let assemblyFormat = "$value attr-dict `:` type($value) `to` type($result)";
}

def Cxx_ExtractValueOp : Cxx_Op<"extractvalue", [Pure]> {
  let arguments = (ins AnyType:$container, I64Attr:$position);

  let results = (outs AnyType:$result);

  let assemblyFormat = "$container `[` $position `]` attr-dict `:` type($container) `to` type($result)";

  let builders = [
    OpBuilder<(ins "Type":$resultType, "Value":$container, "int64_t":$position),
    [{
      build($_builder, $_state, resultType, container,
            $_builder.getI64IntegerAttr(position));
    }]>
  ];
}

def Cxx_InsertValueOp : Cxx_Op<"insertvalue", [Pure, AllTypesMatch<["container", "result"]>]> {
  let arguments = (ins AnyType:$container, AnyType:$value, I64Attr:$position);

  let results = (outs AnyType:$result);

  let assemblyFormat = "$value `,` $container `[` $position `]` attr-dict `:` type($container) `,` type($value)";

  let builders = [
    OpBuilder<(ins "Type":$resultType, "Value":$container, "Value":$value, "int64_t":$position),
    [{
      build($_builder, $_state, resultType, container, value,
            $_builder.getI64IntegerAttr(position));
    }]>
  ];
}

def Cxx_PtrToIntOp : Cxx_Op<"ptrtoint", [Pure]> {
  let arguments = (ins Cxx_PointerType:$value);

  let results = (outs AnySignlessInteger:$result);

  let assemblyFormat = "$value attr-dict `:` type($value) `to` type($result)";
}

def Cxx_IntToPtrOp : Cxx_Op<"inttoptr"> {
  let arguments = (ins AnySignlessInteger:$value);

  let results = (outs Cxx_PointerType:$result);

  let assemblyFormat = "$value attr-dict `:` type($value) `to` type($result)";
}

//
// control flow ops
//

def Cxx_LabelOp : Cxx_Op<"label"> {
  let arguments = (ins StringProp:$name, I64Attr:$cleanup_depth);

  let assemblyFormat = "$name `cleanup_depth` $cleanup_depth attr-dict";
}

def Cxx_GotoOp : Cxx_Op<"goto", [AttrSizedOperandSegments]> {
  let arguments = (ins
      Variadic<Cxx_PointerType>:$addresses
    , Variadic<Cxx_PointerType>:$activeFlags
    , ArrayAttr:$destructors
    , ArrayAttr:$depths
    , DenseI32ArrayAttr:$activeFlagIndices
    , DenseI64ArrayAttr:$elementCounts
    , Variadic<Cxx_PointerType>:$initializedCounts
    , DefaultValuedAttr<DenseI32ArrayAttr, "{}">:$initializedCountIndices
    , StringProp:$label
  );

  let assemblyFormat = "$label `(` $addresses `:` type($addresses) `)` `destructors` $destructors `depths` $depths `flags` `(` $activeFlags `:` type($activeFlags) `)` `active` $activeFlagIndices `counts` $elementCounts (`initialized` `(` $initializedCounts^ `:` type($initializedCounts) `)`)? prop-dict attr-dict";
}

def Cxx_LabelAddressOp : Cxx_Op<"label_address"> {
  let arguments = (ins StringProp:$label_name,
                       OptionalAttr<I32Attr>:$tag_id,
                       OptionalAttr<StrAttr>:$func_name);
  let results   = (outs Cxx_PointerType:$result);

  let assemblyFormat = "$label_name prop-dict attr-dict `:` type($result)";
}

def Cxx_IndirectGotoOp : Cxx_Op<"indirect_goto", [Terminator]> {
  let arguments = (ins AnyType:$target);
  let successors = (successor VariadicSuccessor<AnySuccessor>:$destinations);

  let assemblyFormat = "$target `[` $destinations `]` attr-dict `:` type($target)";
}

def Cxx_CleanupBranchOp : Cxx_Op<"cleanup_branch",
    [Terminator, AttrSizedOperandSegments]> {
  let arguments = (ins
      Variadic<Cxx_PointerType>:$addresses
    , Variadic<Cxx_PointerType>:$activeFlags
    , ArrayAttr:$destructors
    , DenseI32ArrayAttr:$activeFlagIndices
    , DenseI64ArrayAttr:$elementCounts
    , Variadic<Cxx_PointerType>:$initializedCounts
    , DefaultValuedAttr<DenseI32ArrayAttr, "{}">:$initializedCountIndices
  );

  let successors = (successor AnySuccessor:$dest);

  let assemblyFormat = "`(` $addresses `:` type($addresses) `)` `destructors` $destructors `flags` `(` $activeFlags `:` type($activeFlags) `)` `active` $activeFlagIndices `counts` $elementCounts (`initialized` `(` $initializedCounts^ `:` type($initializedCounts) `)`)? $dest prop-dict attr-dict";
}

//
// builtin ops
//

def Cxx_BuiltinCallOp : Cxx_Op<"builtin.call"> {
  let arguments = (ins
      StringProp:$builtin_name
    , Variadic<AnyType>:$inputs
  );

  let results = (outs Optional<AnyType>:$result);
  let assemblyFormat = "$builtin_name `(` $inputs `)` attr-dict `:` functional-type($inputs, results)";
}

//
// todo ops
//

def Cxx_TodoExprOp : Cxx_Op<"todo.expr"> {
  let arguments = (ins StringProp:$message);
  let results = (outs Cxx_ExprType:$result);
  let assemblyFormat = "$message attr-dict `:` type($result)";
  let builders =
      [OpBuilder<
           (ins "::llvm::StringRef":$message),
           [{ build($_builder, $_state, $_builder.getType<ExprType>(), message); }]>,
  ];
}

def Cxx_TodoStmtOp : Cxx_Op<"todo.stmt"> {
  let arguments = (ins StringProp:$message);
  let results = (outs);
  let assemblyFormat = "$message attr-dict";
}

def BitfieldLoadOp : Cxx_Op<"bitfield.load"> {
  let arguments = (ins Cxx_PointerType:$addr,
                       I32Attr:$bit_offset, I32Attr:$bit_width,
                       I64Attr:$storage_size, I64Attr:$alignment,
                       BoolAttr:$is_signed, UnitAttr:$volatile_);
  let results = (outs AnySignlessInteger:$result);
  let assemblyFormat = "(`volatile` $volatile_^)? $addr prop-dict attr-dict `:` type($addr) `->` type($result)";
}

def BitfieldStoreOp : Cxx_Op<"bitfield.store"> {
  let arguments = (ins AnySignlessInteger:$value, Cxx_PointerType:$addr,
                       I32Attr:$bit_offset, I32Attr:$bit_width,
                       I64Attr:$storage_size, I64Attr:$alignment,
                       UnitAttr:$volatile_);
  let assemblyFormat = "(`volatile` $volatile_^)? $value `,` $addr prop-dict attr-dict `:` type($value) `,` type($addr)";
}
