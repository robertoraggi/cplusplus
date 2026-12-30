// Generated file by: gen_token_fwd_h.ts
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

#include <cxx/cxx_fwd.h>

#include <cstdint>
#include <optional>

namespace cxx {

union TokenValue;
class Token;

#define FOR_EACH_BASE_TOKEN(V)                                    \
  V(EOF_SYMBOL, "<eof_symbol>")                                   \
  V(ERROR, "<error>")                                             \
  V(COMMENT, "<comment>")                                         \
  V(IDENTIFIER, "<identifier>")                                   \
  V(CHARACTER_LITERAL, "<character_literal>")                     \
  V(FLOATING_POINT_LITERAL, "<floating_point_literal>")           \
  V(INTEGER_LITERAL, "<integer_literal>")                         \
  V(STRING_LITERAL, "<string_literal>")                           \
  V(USER_DEFINED_STRING_LITERAL, "<user_defined_string_literal>") \
  V(UTF16_STRING_LITERAL, "<utf16_string_literal>")               \
  V(UTF32_STRING_LITERAL, "<utf32_string_literal>")               \
  V(UTF8_STRING_LITERAL, "<utf8_string_literal>")                 \
  V(WIDE_STRING_LITERAL, "<wide_string_literal>")                 \
  V(PP_INTERNAL_VARIABLE, "<pp_internal_variable>")               \
  V(CODE_COMPLETION, "<code_completion>")                         \
  V(PRAGMA_PACK, "<pragma_pack>")

#define FOR_EACH_OPERATOR(V)      \
  V(AMP_AMP, "&&")                \
  V(AMP_EQUAL, "&=")              \
  V(AMP, "&")                     \
  V(BAR_BAR, "||")                \
  V(BAR_EQUAL, "|=")              \
  V(BAR, "|")                     \
  V(CARET_CARET, "^^")            \
  V(CARET_EQUAL, "^=")            \
  V(CARET, "^")                   \
  V(COLON_COLON, "::")            \
  V(COLON, ":")                   \
  V(COMMA, ",")                   \
  V(DELETE_ARRAY, "delete[]")     \
  V(DOT_DOT_DOT, "...")           \
  V(DOT_STAR, ".*")               \
  V(DOT, ".")                     \
  V(EQUAL_EQUAL, "==")            \
  V(EQUAL, "=")                   \
  V(EXCLAIM_EQUAL, "!=")          \
  V(EXCLAIM, "!")                 \
  V(GREATER_EQUAL, ">=")          \
  V(GREATER_GREATER_EQUAL, ">>=") \
  V(GREATER_GREATER, ">>")        \
  V(GREATER, ">")                 \
  V(HASH_HASH, "##")              \
  V(HASH, "#")                    \
  V(LBRACE, "{")                  \
  V(LBRACKET, "[")                \
  V(LESS_EQUAL_GREATER, "<=>")    \
  V(LESS_EQUAL, "<=")             \
  V(LESS_LESS_EQUAL, "<<=")       \
  V(LESS_LESS, "<<")              \
  V(LESS, "<")                    \
  V(LPAREN, "(")                  \
  V(MINUS_EQUAL, "-=")            \
  V(MINUS_GREATER_STAR, "->*")    \
  V(MINUS_GREATER, "->")          \
  V(MINUS_MINUS, "--")            \
  V(MINUS, "-")                   \
  V(NEW_ARRAY, "new[]")           \
  V(PERCENT_EQUAL, "%=")          \
  V(PERCENT, "%")                 \
  V(PLUS_EQUAL, "+=")             \
  V(PLUS_PLUS, "++")              \
  V(PLUS, "+")                    \
  V(QUESTION, "?")                \
  V(RBRACE, "}")                  \
  V(RBRACKET, "]")                \
  V(RPAREN, ")")                  \
  V(SEMICOLON, ";")               \
  V(SLASH_EQUAL, "/=")            \
  V(SLASH, "/")                   \
  V(STAR_EQUAL, "*=")             \
  V(STAR, "*")                    \
  V(TILDE, "~")

#define FOR_EACH_KEYWORD(V)                             \
  V(_ALIGNAS, "_Alignas")                               \
  V(_ATOMIC, "_Atomic")                                 \
  V(_BITINT, "_BitInt")                                 \
  V(_COMPLEX, "_Complex")                               \
  V(_DECIMAL128, "_Decimal128")                         \
  V(_DECIMAL32, "_Decimal32")                           \
  V(_DECIMAL64, "_Decimal64")                           \
  V(_FLOAT16, "_Float16")                               \
  V(_GENERIC, "_Generic")                               \
  V(_IMAGINARY, "_Imaginary")                           \
  V(_NONNULL, "_Nonnull")                               \
  V(_NORETURN, "_Noreturn")                             \
  V(_NULL_UNSPECIFIED, "_Null_unspecified")             \
  V(_NULLABLE, "_Nullable")                             \
  V(_NULLABLE_RESULT, "_Nullable_result")               \
  V(__SVBFLOAT16_T, "__SVBfloat16_t")                   \
  V(__SVBOOL_T, "__SVBool_t")                           \
  V(__SVCOUNT_T, "__SVCount_t")                         \
  V(__SVFLOAT16_T, "__SVFloat16_t")                     \
  V(__SVFLOAT32_T, "__SVFloat32_t")                     \
  V(__SVFLOAT64_T, "__SVFloat64_t")                     \
  V(__SVINT16_T, "__SVInt16_t")                         \
  V(__SVINT32_T, "__SVInt32_t")                         \
  V(__SVINT64_T, "__SVInt64_t")                         \
  V(__SVINT8_T, "__SVInt8_t")                           \
  V(__SVMFLOAT8_T, "__SVMfloat8_t")                     \
  V(__SVUINT16_T, "__SVUint16_t")                       \
  V(__SVUINT32_T, "__SVUint32_t")                       \
  V(__SVUINT64_T, "__SVUint64_t")                       \
  V(__SVUINT8_T, "__SVUint8_t")                         \
  V(__ATTRIBUTE__, "__attribute__")                     \
  V(__BUILTIN_BIT_CAST, "__builtin_bit_cast")           \
  V(__BUILTIN_CONVERTVECTOR, "__builtin_convertvector") \
  V(__BUILTIN_META_INFO, "__builtin_meta_info")         \
  V(__BUILTIN_OFFSETOF, "__builtin_offsetof")           \
  V(__BUILTIN_VA_ARG, "__builtin_va_arg")               \
  V(__BUILTIN_VA_LIST, "__builtin_va_list")             \
  V(__COMPLEX__, "__complex__")                         \
  V(__EXTENSION__, "__extension__")                     \
  V(__FLOAT128, "__float128")                           \
  V(__FLOAT80, "__float80")                             \
  V(__FP16, "__fp16")                                   \
  V(__IMAG__, "__imag__")                               \
  V(__INT128, "__int128")                               \
  V(__INT128_T, "__int128_t")                           \
  V(__INT64, "__int64")                                 \
  V(__REAL__, "__real__")                               \
  V(__RESTRICT__, "__restrict__")                       \
  V(__THREAD, "__thread")                               \
  V(__UINT128_T, "__uint128_t")                         \
  V(__UNDERLYING_TYPE, "__underlying_type")             \
  V(ALIGNAS, "alignas")                                 \
  V(ALIGNOF, "alignof")                                 \
  V(ASM, "asm")                                         \
  V(AUTO, "auto")                                       \
  V(BOOL, "bool")                                       \
  V(BREAK, "break")                                     \
  V(CASE, "case")                                       \
  V(CATCH, "catch")                                     \
  V(CHAR, "char")                                       \
  V(CHAR16_T, "char16_t")                               \
  V(CHAR32_T, "char32_t")                               \
  V(CHAR8_T, "char8_t")                                 \
  V(CLASS, "class")                                     \
  V(CO_AWAIT, "co_await")                               \
  V(CO_RETURN, "co_return")                             \
  V(CO_YIELD, "co_yield")                               \
  V(CONCEPT, "concept")                                 \
  V(CONST, "const")                                     \
  V(CONST_CAST, "const_cast")                           \
  V(CONSTEVAL, "consteval")                             \
  V(CONSTEXPR, "constexpr")                             \
  V(CONSTINIT, "constinit")                             \
  V(CONTINUE, "continue")                               \
  V(DECLTYPE, "decltype")                               \
  V(DEFAULT, "default")                                 \
  V(DELETE, "delete")                                   \
  V(DO, "do")                                           \
  V(DOUBLE, "double")                                   \
  V(DYNAMIC_CAST, "dynamic_cast")                       \
  V(ELSE, "else")                                       \
  V(ENUM, "enum")                                       \
  V(EXPLICIT, "explicit")                               \
  V(EXPORT, "export")                                   \
  V(EXTERN, "extern")                                   \
  V(FALSE, "false")                                     \
  V(FLOAT, "float")                                     \
  V(FOR, "for")                                         \
  V(FRIEND, "friend")                                   \
  V(GOTO, "goto")                                       \
  V(IF, "if")                                           \
  V(IMPORT, "import")                                   \
  V(INLINE, "inline")                                   \
  V(INT, "int")                                         \
  V(LONG, "long")                                       \
  V(MODULE, "module")                                   \
  V(MUTABLE, "mutable")                                 \
  V(NAMESPACE, "namespace")                             \
  V(NEW, "new")                                         \
  V(NOEXCEPT, "noexcept")                               \
  V(NULLPTR, "nullptr")                                 \
  V(OPERATOR, "operator")                               \
  V(PRIVATE, "private")                                 \
  V(PROTECTED, "protected")                             \
  V(PUBLIC, "public")                                   \
  V(REGISTER, "register")                               \
  V(REINTERPRET_CAST, "reinterpret_cast")               \
  V(REQUIRES, "requires")                               \
  V(RETURN, "return")                                   \
  V(SHORT, "short")                                     \
  V(SIGNED, "signed")                                   \
  V(SIZEOF, "sizeof")                                   \
  V(STATIC, "static")                                   \
  V(STATIC_ASSERT, "static_assert")                     \
  V(STATIC_CAST, "static_cast")                         \
  V(STRUCT, "struct")                                   \
  V(SWITCH, "switch")                                   \
  V(TEMPLATE, "template")                               \
  V(THIS, "this")                                       \
  V(THREAD_LOCAL, "thread_local")                       \
  V(THROW, "throw")                                     \
  V(TRUE, "true")                                       \
  V(TRY, "try")                                         \
  V(TYPEDEF, "typedef")                                 \
  V(TYPEID, "typeid")                                   \
  V(TYPENAME, "typename")                               \
  V(TYPEOF, "typeof")                                   \
  V(TYPEOF_UNQUAL, "typeof_unqual")                     \
  V(UNION, "union")                                     \
  V(UNSIGNED, "unsigned")                               \
  V(USING, "using")                                     \
  V(VIRTUAL, "virtual")                                 \
  V(VOID, "void")                                       \
  V(VOLATILE, "volatile")                               \
  V(WCHAR_T, "wchar_t")                                 \
  V(WHILE, "while")

#define FOR_EACH_BUILTIN_TYPE_TRAIT(V)                                \
  V(__ARRAY_RANK, "__array_rank")                                     \
  V(__BUILTIN_TYPES_COMPATIBLE_P, "__builtin_types_compatible_p")     \
  V(__HAS_TRIVIAL_CONSTRUCTOR, "__has_trivial_constructor")           \
  V(__HAS_TRIVIAL_DESTRUCTOR, "__has_trivial_destructor")             \
  V(__HAS_UNIQUE_OBJECT_REPRESENTATIONS,                              \
    "__has_unique_object_representations")                            \
  V(__HAS_VIRTUAL_DESTRUCTOR, "__has_virtual_destructor")             \
  V(__IS_ABSTRACT, "__is_abstract")                                   \
  V(__IS_AGGREGATE, "__is_aggregate")                                 \
  V(__IS_ARITHMETIC, "__is_arithmetic")                               \
  V(__IS_ARRAY, "__is_array")                                         \
  V(__IS_ASSIGNABLE, "__is_assignable")                               \
  V(__IS_BASE_OF, "__is_base_of")                                     \
  V(__IS_BOUNDED_ARRAY, "__is_bounded_array")                         \
  V(__IS_CLASS, "__is_class")                                         \
  V(__IS_COMPOUND, "__is_compound")                                   \
  V(__IS_CONST, "__is_const")                                         \
  V(__IS_CONSTRUCTIBLE, "__is_constructible")                         \
  V(__IS_CONVERTIBLE_TO, "__is_convertible_to")                       \
  V(__IS_CONVERTIBLE, "__is_convertible")                             \
  V(__IS_DESTRUCTIBLE, "__is_destructible")                           \
  V(__IS_EMPTY, "__is_empty")                                         \
  V(__IS_ENUM, "__is_enum")                                           \
  V(__IS_FINAL, "__is_final")                                         \
  V(__IS_FLOATING_POINT, "__is_floating_point")                       \
  V(__IS_FUNCTION, "__is_function")                                   \
  V(__IS_FUNDAMENTAL, "__is_fundamental")                             \
  V(__IS_INTEGRAL, "__is_integral")                                   \
  V(__IS_LAYOUT_COMPATIBLE, "__is_layout_compatible")                 \
  V(__IS_LITERAL_TYPE, "__is_literal_type")                           \
  V(__IS_LVALUE_REFERENCE, "__is_lvalue_reference")                   \
  V(__IS_MEMBER_FUNCTION_POINTER, "__is_member_function_pointer")     \
  V(__IS_MEMBER_OBJECT_POINTER, "__is_member_object_pointer")         \
  V(__IS_MEMBER_POINTER, "__is_member_pointer")                       \
  V(__IS_NOTHROW_ASSIGNABLE, "__is_nothrow_assignable")               \
  V(__IS_NOTHROW_CONSTRUCTIBLE, "__is_nothrow_constructible")         \
  V(__IS_NOTHROW_DESTRUCTIBLE, "__is_nothrow_destructible")           \
  V(__IS_NULL_POINTER, "__is_null_pointer")                           \
  V(__IS_OBJECT, "__is_object")                                       \
  V(__IS_POD, "__is_pod")                                             \
  V(__IS_POINTER, "__is_pointer")                                     \
  V(__IS_POLYMORPHIC, "__is_polymorphic")                             \
  V(__IS_REFERENCE, "__is_reference")                                 \
  V(__IS_RVALUE_REFERENCE, "__is_rvalue_reference")                   \
  V(__IS_SAME_AS, "__is_same_as")                                     \
  V(__IS_SAME, "__is_same")                                           \
  V(__IS_SCALAR, "__is_scalar")                                       \
  V(__IS_SCOPED_ENUM, "__is_scoped_enum")                             \
  V(__IS_SIGNED, "__is_signed")                                       \
  V(__IS_STANDARD_LAYOUT, "__is_standard_layout")                     \
  V(__IS_SWAPPABLE_WITH, "__is_swappable_with")                       \
  V(__IS_TRIVIAL, "__is_trivial")                                     \
  V(__IS_TRIVIALLY_ASSIGNABLE, "__is_trivially_assignable")           \
  V(__IS_TRIVIALLY_CONSTRUCTIBLE, "__is_trivially_constructible")     \
  V(__IS_TRIVIALLY_COPYABLE, "__is_trivially_copyable")               \
  V(__IS_TRIVIALLY_DESTRUCTIBLE, "__is_trivially_destructible")       \
  V(__IS_UNBOUNDED_ARRAY, "__is_unbounded_array")                     \
  V(__IS_UNION, "__is_union")                                         \
  V(__IS_UNSIGNED, "__is_unsigned")                                   \
  V(__IS_VOID, "__is_void")                                           \
  V(__IS_VOLATILE, "__is_volatile")                                   \
  V(__REFERENCE_CONSTRUCTS_FROM_TEMPORARY,                            \
    "__reference_constructs_from_temporary")                          \
  V(__REFERENCE_CONVERTS_FROM_TEMPORARY,                              \
    "__reference_converts_from_temporary")                            \
  V(__BUILTIN_IS_STRUCTURAL, "__builtin_is_structural")               \
  V(__BUILTIN_IS_IMPLICIT_LIFETIME, "__builtin_is_implicit_lifetime") \
  V(__BUILTIN_IS_VIRTUAL_BASE_OF, "__builtin_is_virtual_base_of")     \
  V(__BUILTIN_LT_SYNTHESIZES_FROM_SPACESHIP,                          \
    "__builtin_lt_synthesizes_from_spaceship")                        \
  V(__BUILTIN_LE_SYNTHESIZES_FROM_SPACESHIP,                          \
    "__builtin_le_synthesizes_from_spaceship")                        \
  V(__BUILTIN_GT_SYNTHESIZES_FROM_SPACESHIP,                          \
    "__builtin_gt_synthesizes_from_spaceship")                        \
  V(__BUILTIN_GE_SYNTHESIZES_FROM_SPACESHIP,                          \
    "__builtin_ge_synthesizes_from_spaceship")                        \
  V(__IS_POINTER_INTERCONVERTIBLE_BASE_OF,                            \
    "__is_pointer_interconvertible_base_of")

#define FOR_EACH_UNARY_BUILTIN_TYPE_TRAIT(V)          \
  V(__ADD_LVALUE_REFERENCE, "__add_lvalue_reference") \
  V(__ADD_POINTER, "__add_pointer")                   \
  V(__ADD_RVALUE_REFERENCE, "__add_rvalue_reference") \
  V(__DECAY, "__decay")                               \
  V(__MAKE_SIGNED, "__make_signed")                   \
  V(__MAKE_UNSIGNED, "__make_unsigned")               \
  V(__REMOVE_ALL_EXTENTS, "__remove_all_extents")     \
  V(__REMOVE_CONST, "__remove_const")                 \
  V(__REMOVE_CV, "__remove_cv")                       \
  V(__REMOVE_CVREF, "__remove_cvref")                 \
  V(__REMOVE_EXTENT, "__remove_extent")               \
  V(__REMOVE_POINTER, "__remove_pointer")             \
  V(__REMOVE_REFERENCE_T, "__remove_reference_t")     \
  V(__REMOVE_RESTRICT, "__remove_restrict")           \
  V(__REMOVE_VOLATILE, "__remove_volatile")

#define FOR_EACH_BINARY_BUILTIN_TYPE_TRAIT(V)

#define FOR_EACH_BUILTIN_FUNCTION(V)                                          \
  V(__ATOMIC_ADD_FETCH, "__atomic_add_fetch")                                 \
  V(__ATOMIC_ALWAYS_LOCK_FREE, "__atomic_always_lock_free")                   \
  V(__ATOMIC_AND_FETCH, "__atomic_and_fetch")                                 \
  V(__ATOMIC_CLEAR, "__atomic_clear")                                         \
  V(__ATOMIC_COMPARE_EXCHANGE, "__atomic_compare_exchange")                   \
  V(__ATOMIC_COMPARE_EXCHANGE_N, "__atomic_compare_exchange_n")               \
  V(__ATOMIC_EXCHANGE, "__atomic_exchange")                                   \
  V(__ATOMIC_EXCHANGE_N, "__atomic_exchange_n")                               \
  V(__ATOMIC_FETCH_ADD, "__atomic_fetch_add")                                 \
  V(__ATOMIC_FETCH_AND, "__atomic_fetch_and")                                 \
  V(__ATOMIC_FETCH_NAND, "__atomic_fetch_nand")                               \
  V(__ATOMIC_FETCH_OR, "__atomic_fetch_or")                                   \
  V(__ATOMIC_FETCH_SUB, "__atomic_fetch_sub")                                 \
  V(__ATOMIC_FETCH_XOR, "__atomic_fetch_xor")                                 \
  V(__ATOMIC_IS_LOCK_FREE, "__atomic_is_lock_free")                           \
  V(__ATOMIC_LOAD, "__atomic_load")                                           \
  V(__ATOMIC_LOAD_N, "__atomic_load_n")                                       \
  V(__ATOMIC_NAND_FETCH, "__atomic_nand_fetch")                               \
  V(__ATOMIC_OR_FETCH, "__atomic_or_fetch")                                   \
  V(__ATOMIC_SIGNAL_FENCE, "__atomic_signal_fence")                           \
  V(__ATOMIC_STORE, "__atomic_store")                                         \
  V(__ATOMIC_STORE_N, "__atomic_store_n")                                     \
  V(__ATOMIC_SUB_FETCH, "__atomic_sub_fetch")                                 \
  V(__ATOMIC_TEST_AND_SET, "__atomic_test_and_set")                           \
  V(__ATOMIC_THREAD_FENCE, "__atomic_thread_fence")                           \
  V(__ATOMIC_XOR_FETCH, "__atomic_xor_fetch")                                 \
  V(__BUILTIN_COLUMN, "__builtin_COLUMN")                                     \
  V(__BUILTIN_FILE, "__builtin_FILE")                                         \
  V(__BUILTIN_FUNCTION, "__builtin_FUNCTION")                                 \
  V(__BUILTIN_LINE, "__builtin_LINE")                                         \
  V(__BUILTIN__EXIT, "__builtin__Exit")                                       \
  V(__BUILTIN___CFSTRINGMAKECONSTANTSTRING,                                   \
    "__builtin___CFStringMakeConstantString")                                 \
  V(__BUILTIN___COSPI, "__builtin___cospi")                                   \
  V(__BUILTIN___COSPIF, "__builtin___cospif")                                 \
  V(__BUILTIN___EXP10, "__builtin___exp10")                                   \
  V(__BUILTIN___EXP10F, "__builtin___exp10f")                                 \
  V(__BUILTIN___FINITE, "__builtin___finite")                                 \
  V(__BUILTIN___FINITEF, "__builtin___finitef")                               \
  V(__BUILTIN___FINITEL, "__builtin___finitel")                               \
  V(__BUILTIN___SINPI, "__builtin___sinpi")                                   \
  V(__BUILTIN___SINPIF, "__builtin___sinpif")                                 \
  V(__BUILTIN___TANPI, "__builtin___tanpi")                                   \
  V(__BUILTIN___TANPIF, "__builtin___tanpif")                                 \
  V(__BUILTIN_ABORT, "__builtin_abort")                                       \
  V(__BUILTIN_ABS, "__builtin_abs")                                           \
  V(__BUILTIN_ACOS, "__builtin_acos")                                         \
  V(__BUILTIN_ACOSF, "__builtin_acosf")                                       \
  V(__BUILTIN_ACOSH, "__builtin_acosh")                                       \
  V(__BUILTIN_ACOSHF, "__builtin_acoshf")                                     \
  V(__BUILTIN_ACOSHL, "__builtin_acoshl")                                     \
  V(__BUILTIN_ACOSL, "__builtin_acosl")                                       \
  V(__BUILTIN_ADD_OVERFLOW, "__builtin_add_overflow")                         \
  V(__BUILTIN_ADDC, "__builtin_addc")                                         \
  V(__BUILTIN_ADDCB, "__builtin_addcb")                                       \
  V(__BUILTIN_ADDCL, "__builtin_addcl")                                       \
  V(__BUILTIN_ADDCLL, "__builtin_addcll")                                     \
  V(__BUILTIN_ADDCS, "__builtin_addcs")                                       \
  V(__BUILTIN_ADDRESSOF, "__builtin_addressof")                               \
  V(__BUILTIN_ALIGNED_ALLOC, "__builtin_aligned_alloc")                       \
  V(__BUILTIN_ALLOCA, "__builtin_alloca")                                     \
  V(__BUILTIN_ALLOCA_WITH_ALIGN, "__builtin_alloca_with_align")               \
  V(__BUILTIN_ASIN, "__builtin_asin")                                         \
  V(__BUILTIN_ASINF, "__builtin_asinf")                                       \
  V(__BUILTIN_ASINH, "__builtin_asinh")                                       \
  V(__BUILTIN_ASINHF, "__builtin_asinhf")                                     \
  V(__BUILTIN_ASINHL, "__builtin_asinhl")                                     \
  V(__BUILTIN_ASINL, "__builtin_asinl")                                       \
  V(__BUILTIN_ASSUME, "__builtin_assume")                                     \
  V(__BUILTIN_ASSUME_ALIGNED, "__builtin_assume_aligned")                     \
  V(__BUILTIN_ASSUME_DEREFERENCEABLE, "__builtin_assume_dereferenceable")     \
  V(__BUILTIN_ATAN, "__builtin_atan")                                         \
  V(__BUILTIN_ATAN2, "__builtin_atan2")                                       \
  V(__BUILTIN_ATAN2F, "__builtin_atan2f")                                     \
  V(__BUILTIN_ATAN2L, "__builtin_atan2l")                                     \
  V(__BUILTIN_ATANF, "__builtin_atanf")                                       \
  V(__BUILTIN_ATANH, "__builtin_atanh")                                       \
  V(__BUILTIN_ATANHF, "__builtin_atanhf")                                     \
  V(__BUILTIN_ATANHL, "__builtin_atanhl")                                     \
  V(__BUILTIN_ATANL, "__builtin_atanl")                                       \
  V(__BUILTIN_BCMP, "__builtin_bcmp")                                         \
  V(__BUILTIN_BCOPY, "__builtin_bcopy")                                       \
  V(__BUILTIN_BSWAP16, "__builtin_bswap16")                                   \
  V(__BUILTIN_BSWAP32, "__builtin_bswap32")                                   \
  V(__BUILTIN_BSWAP64, "__builtin_bswap64")                                   \
  V(__BUILTIN_BZERO, "__builtin_bzero")                                       \
  V(__BUILTIN_C23_VA_START, "__builtin_c23_va_start")                         \
  V(__BUILTIN_CABS, "__builtin_cabs")                                         \
  V(__BUILTIN_CABSF, "__builtin_cabsf")                                       \
  V(__BUILTIN_CABSL, "__builtin_cabsl")                                       \
  V(__BUILTIN_CACOS, "__builtin_cacos")                                       \
  V(__BUILTIN_CACOSF, "__builtin_cacosf")                                     \
  V(__BUILTIN_CACOSH, "__builtin_cacosh")                                     \
  V(__BUILTIN_CACOSHF, "__builtin_cacoshf")                                   \
  V(__BUILTIN_CACOSHL, "__builtin_cacoshl")                                   \
  V(__BUILTIN_CACOSL, "__builtin_cacosl")                                     \
  V(__BUILTIN_CARG, "__builtin_carg")                                         \
  V(__BUILTIN_CARGF, "__builtin_cargf")                                       \
  V(__BUILTIN_CARGL, "__builtin_cargl")                                       \
  V(__BUILTIN_CASIN, "__builtin_casin")                                       \
  V(__BUILTIN_CASINF, "__builtin_casinf")                                     \
  V(__BUILTIN_CASINH, "__builtin_casinh")                                     \
  V(__BUILTIN_CASINHF, "__builtin_casinhf")                                   \
  V(__BUILTIN_CASINHL, "__builtin_casinhl")                                   \
  V(__BUILTIN_CASINL, "__builtin_casinl")                                     \
  V(__BUILTIN_CATAN, "__builtin_catan")                                       \
  V(__BUILTIN_CATANF, "__builtin_catanf")                                     \
  V(__BUILTIN_CATANH, "__builtin_catanh")                                     \
  V(__BUILTIN_CATANHF, "__builtin_catanhf")                                   \
  V(__BUILTIN_CATANHL, "__builtin_catanhl")                                   \
  V(__BUILTIN_CATANL, "__builtin_catanl")                                     \
  V(__BUILTIN_CBRT, "__builtin_cbrt")                                         \
  V(__BUILTIN_CBRTF, "__builtin_cbrtf")                                       \
  V(__BUILTIN_CBRTL, "__builtin_cbrtl")                                       \
  V(__BUILTIN_CCOS, "__builtin_ccos")                                         \
  V(__BUILTIN_CCOSF, "__builtin_ccosf")                                       \
  V(__BUILTIN_CCOSH, "__builtin_ccosh")                                       \
  V(__BUILTIN_CCOSHF, "__builtin_ccoshf")                                     \
  V(__BUILTIN_CCOSHL, "__builtin_ccoshl")                                     \
  V(__BUILTIN_CCOSL, "__builtin_ccosl")                                       \
  V(__BUILTIN_CEIL, "__builtin_ceil")                                         \
  V(__BUILTIN_CEILF, "__builtin_ceilf")                                       \
  V(__BUILTIN_CEILL, "__builtin_ceill")                                       \
  V(__BUILTIN_CEXP, "__builtin_cexp")                                         \
  V(__BUILTIN_CEXPF, "__builtin_cexpf")                                       \
  V(__BUILTIN_CEXPL, "__builtin_cexpl")                                       \
  V(__BUILTIN_CIMAG, "__builtin_cimag")                                       \
  V(__BUILTIN_CIMAGF, "__builtin_cimagf")                                     \
  V(__BUILTIN_CIMAGL, "__builtin_cimagl")                                     \
  V(__BUILTIN_CLOG, "__builtin_clog")                                         \
  V(__BUILTIN_CLOGF, "__builtin_clogf")                                       \
  V(__BUILTIN_CLOGL, "__builtin_clogl")                                       \
  V(__BUILTIN_CLRSB, "__builtin_clrsb")                                       \
  V(__BUILTIN_CLRSBL, "__builtin_clrsbl")                                     \
  V(__BUILTIN_CLRSBLL, "__builtin_clrsbll")                                   \
  V(__BUILTIN_CLZ, "__builtin_clz")                                           \
  V(__BUILTIN_CLZG, "__builtin_clzg")                                         \
  V(__BUILTIN_CLZL, "__builtin_clzl")                                         \
  V(__BUILTIN_CLZLL, "__builtin_clzll")                                       \
  V(__BUILTIN_CLZS, "__builtin_clzs")                                         \
  V(__BUILTIN_COMPLEX, "__builtin_complex")                                   \
  V(__BUILTIN_CONJ, "__builtin_conj")                                         \
  V(__BUILTIN_CONJF, "__builtin_conjf")                                       \
  V(__BUILTIN_CONJL, "__builtin_conjl")                                       \
  V(__BUILTIN_CONSTANT_P, "__builtin_constant_p")                             \
  V(__BUILTIN_COPYSIGN, "__builtin_copysign")                                 \
  V(__BUILTIN_COPYSIGNF, "__builtin_copysignf")                               \
  V(__BUILTIN_COPYSIGNL, "__builtin_copysignl")                               \
  V(__BUILTIN_CORO_DESTROY, "__builtin_coro_destroy")                         \
  V(__BUILTIN_CORO_DONE, "__builtin_coro_done")                               \
  V(__BUILTIN_CORO_NOOP, "__builtin_coro_noop")                               \
  V(__BUILTIN_CORO_PROMISE, "__builtin_coro_promise")                         \
  V(__BUILTIN_CORO_RESUME, "__builtin_coro_resume")                           \
  V(__BUILTIN_COS, "__builtin_cos")                                           \
  V(__BUILTIN_COSF, "__builtin_cosf")                                         \
  V(__BUILTIN_COSH, "__builtin_cosh")                                         \
  V(__BUILTIN_COSHF, "__builtin_coshf")                                       \
  V(__BUILTIN_COSHL, "__builtin_coshl")                                       \
  V(__BUILTIN_COSL, "__builtin_cosl")                                         \
  V(__BUILTIN_CPOW, "__builtin_cpow")                                         \
  V(__BUILTIN_CPOWF, "__builtin_cpowf")                                       \
  V(__BUILTIN_CPOWL, "__builtin_cpowl")                                       \
  V(__BUILTIN_CPROJ, "__builtin_cproj")                                       \
  V(__BUILTIN_CPROJF, "__builtin_cprojf")                                     \
  V(__BUILTIN_CPROJL, "__builtin_cprojl")                                     \
  V(__BUILTIN_CREAL, "__builtin_creal")                                       \
  V(__BUILTIN_CREALF, "__builtin_crealf")                                     \
  V(__BUILTIN_CREALL, "__builtin_creall")                                     \
  V(__BUILTIN_CSIN, "__builtin_csin")                                         \
  V(__BUILTIN_CSINF, "__builtin_csinf")                                       \
  V(__BUILTIN_CSINH, "__builtin_csinh")                                       \
  V(__BUILTIN_CSINHF, "__builtin_csinhf")                                     \
  V(__BUILTIN_CSINHL, "__builtin_csinhl")                                     \
  V(__BUILTIN_CSINL, "__builtin_csinl")                                       \
  V(__BUILTIN_CSQRT, "__builtin_csqrt")                                       \
  V(__BUILTIN_CSQRTF, "__builtin_csqrtf")                                     \
  V(__BUILTIN_CSQRTL, "__builtin_csqrtl")                                     \
  V(__BUILTIN_CTAN, "__builtin_ctan")                                         \
  V(__BUILTIN_CTANF, "__builtin_ctanf")                                       \
  V(__BUILTIN_CTANH, "__builtin_ctanh")                                       \
  V(__BUILTIN_CTANHF, "__builtin_ctanhf")                                     \
  V(__BUILTIN_CTANHL, "__builtin_ctanhl")                                     \
  V(__BUILTIN_CTANL, "__builtin_ctanl")                                       \
  V(__BUILTIN_CTZ, "__builtin_ctz")                                           \
  V(__BUILTIN_CTZG, "__builtin_ctzg")                                         \
  V(__BUILTIN_CTZL, "__builtin_ctzl")                                         \
  V(__BUILTIN_CTZLL, "__builtin_ctzll")                                       \
  V(__BUILTIN_CTZS, "__builtin_ctzs")                                         \
  V(__BUILTIN_CXX_CONTROL_BARRIER, "__builtin_cxx_control_barrier")           \
  V(__BUILTIN_CXX_MEMORY_BARRIER, "__builtin_cxx_memory_barrier")             \
  V(__BUILTIN_ELEMENTWISE_ADD_SAT, "__builtin_elementwise_add_sat")           \
  V(__BUILTIN_ELEMENTWISE_SUB_SAT, "__builtin_elementwise_sub_sat")           \
  V(__BUILTIN_ERF, "__builtin_erf")                                           \
  V(__BUILTIN_ERFC, "__builtin_erfc")                                         \
  V(__BUILTIN_ERFCF, "__builtin_erfcf")                                       \
  V(__BUILTIN_ERFCL, "__builtin_erfcl")                                       \
  V(__BUILTIN_ERFF, "__builtin_erff")                                         \
  V(__BUILTIN_ERFL, "__builtin_erfl")                                         \
  V(__BUILTIN_EXIT, "__builtin_exit")                                         \
  V(__BUILTIN_EXP, "__builtin_exp")                                           \
  V(__BUILTIN_EXP2, "__builtin_exp2")                                         \
  V(__BUILTIN_EXP2F, "__builtin_exp2f")                                       \
  V(__BUILTIN_EXP2L, "__builtin_exp2l")                                       \
  V(__BUILTIN_EXPECT, "__builtin_expect")                                     \
  V(__BUILTIN_EXPF, "__builtin_expf")                                         \
  V(__BUILTIN_EXPL, "__builtin_expl")                                         \
  V(__BUILTIN_EXPM1, "__builtin_expm1")                                       \
  V(__BUILTIN_EXPM1F, "__builtin_expm1f")                                     \
  V(__BUILTIN_EXPM1L, "__builtin_expm1l")                                     \
  V(__BUILTIN_FABS, "__builtin_fabs")                                         \
  V(__BUILTIN_FABSF, "__builtin_fabsf")                                       \
  V(__BUILTIN_FABSF128, "__builtin_fabsf128")                                 \
  V(__BUILTIN_FABSL, "__builtin_fabsl")                                       \
  V(__BUILTIN_FDIM, "__builtin_fdim")                                         \
  V(__BUILTIN_FDIMF, "__builtin_fdimf")                                       \
  V(__BUILTIN_FDIML, "__builtin_fdiml")                                       \
  V(__BUILTIN_FFS, "__builtin_ffs")                                           \
  V(__BUILTIN_FFSL, "__builtin_ffsl")                                         \
  V(__BUILTIN_FFSLL, "__builtin_ffsll")                                       \
  V(__BUILTIN_FINITE, "__builtin_finite")                                     \
  V(__BUILTIN_FINITEF, "__builtin_finitef")                                   \
  V(__BUILTIN_FINITEL, "__builtin_finitel")                                   \
  V(__BUILTIN_FLOOR, "__builtin_floor")                                       \
  V(__BUILTIN_FLOORF, "__builtin_floorf")                                     \
  V(__BUILTIN_FLOORL, "__builtin_floorl")                                     \
  V(__BUILTIN_FMA, "__builtin_fma")                                           \
  V(__BUILTIN_FMAF, "__builtin_fmaf")                                         \
  V(__BUILTIN_FMAL, "__builtin_fmal")                                         \
  V(__BUILTIN_FMAX, "__builtin_fmax")                                         \
  V(__BUILTIN_FMAXF, "__builtin_fmaxf")                                       \
  V(__BUILTIN_FMAXIMUM_NUM, "__builtin_fmaximum_num")                         \
  V(__BUILTIN_FMAXIMUM_NUMF, "__builtin_fmaximum_numf")                       \
  V(__BUILTIN_FMAXIMUM_NUML, "__builtin_fmaximum_numl")                       \
  V(__BUILTIN_FMAXL, "__builtin_fmaxl")                                       \
  V(__BUILTIN_FMIN, "__builtin_fmin")                                         \
  V(__BUILTIN_FMINF, "__builtin_fminf")                                       \
  V(__BUILTIN_FMINIMUM_NUM, "__builtin_fminimum_num")                         \
  V(__BUILTIN_FMINIMUM_NUMF, "__builtin_fminimum_numf")                       \
  V(__BUILTIN_FMINIMUM_NUML, "__builtin_fminimum_numl")                       \
  V(__BUILTIN_FMINL, "__builtin_fminl")                                       \
  V(__BUILTIN_FMOD, "__builtin_fmod")                                         \
  V(__BUILTIN_FMODF, "__builtin_fmodf")                                       \
  V(__BUILTIN_FMODL, "__builtin_fmodl")                                       \
  V(__BUILTIN_FPCLASSIFY, "__builtin_fpclassify")                             \
  V(__BUILTIN_FRAME_ADDRESS, "__builtin_frame_address")                       \
  V(__BUILTIN_FREXP, "__builtin_frexp")                                       \
  V(__BUILTIN_FREXPF, "__builtin_frexpf")                                     \
  V(__BUILTIN_FREXPL, "__builtin_frexpl")                                     \
  V(__BUILTIN_HUGE_VAL, "__builtin_huge_val")                                 \
  V(__BUILTIN_HUGE_VALF, "__builtin_huge_valf")                               \
  V(__BUILTIN_HUGE_VALL, "__builtin_huge_vall")                               \
  V(__BUILTIN_HYPOT, "__builtin_hypot")                                       \
  V(__BUILTIN_HYPOTF, "__builtin_hypotf")                                     \
  V(__BUILTIN_HYPOTL, "__builtin_hypotl")                                     \
  V(__BUILTIN_IA32_PAUSE, "__builtin_ia32_pause")                             \
  V(__BUILTIN_ILOGB, "__builtin_ilogb")                                       \
  V(__BUILTIN_ILOGBF, "__builtin_ilogbf")                                     \
  V(__BUILTIN_ILOGBL, "__builtin_ilogbl")                                     \
  V(__BUILTIN_INDEX, "__builtin_index")                                       \
  V(__BUILTIN_INF, "__builtin_inf")                                           \
  V(__BUILTIN_INFF, "__builtin_inff")                                         \
  V(__BUILTIN_INFL, "__builtin_infl")                                         \
  V(__BUILTIN_INVOKE, "__builtin_invoke")                                     \
  V(__BUILTIN_IS_CONSTANT_EVALUATED, "__builtin_is_constant_evaluated")       \
  V(__BUILTIN_IS_WITHIN_LIFETIME, "__builtin_is_within_lifetime")             \
  V(__BUILTIN_ISALNUM, "__builtin_isalnum")                                   \
  V(__BUILTIN_ISALPHA, "__builtin_isalpha")                                   \
  V(__BUILTIN_ISBLANK, "__builtin_isblank")                                   \
  V(__BUILTIN_ISCNTRL, "__builtin_iscntrl")                                   \
  V(__BUILTIN_ISDIGIT, "__builtin_isdigit")                                   \
  V(__BUILTIN_ISFINITE, "__builtin_isfinite")                                 \
  V(__BUILTIN_ISGRAPH, "__builtin_isgraph")                                   \
  V(__BUILTIN_ISGREATER, "__builtin_isgreater")                               \
  V(__BUILTIN_ISGREATEREQUAL, "__builtin_isgreaterequal")                     \
  V(__BUILTIN_ISINF, "__builtin_isinf")                                       \
  V(__BUILTIN_ISLESS, "__builtin_isless")                                     \
  V(__BUILTIN_ISLESSEQUAL, "__builtin_islessequal")                           \
  V(__BUILTIN_ISLESSGREATER, "__builtin_islessgreater")                       \
  V(__BUILTIN_ISLOWER, "__builtin_islower")                                   \
  V(__BUILTIN_ISNAN, "__builtin_isnan")                                       \
  V(__BUILTIN_ISNORMAL, "__builtin_isnormal")                                 \
  V(__BUILTIN_ISPRINT, "__builtin_isprint")                                   \
  V(__BUILTIN_ISPUNCT, "__builtin_ispunct")                                   \
  V(__BUILTIN_ISSPACE, "__builtin_isspace")                                   \
  V(__BUILTIN_ISUNORDERED, "__builtin_isunordered")                           \
  V(__BUILTIN_ISUPPER, "__builtin_isupper")                                   \
  V(__BUILTIN_ISXDIGIT, "__builtin_isxdigit")                                 \
  V(__BUILTIN_LABS, "__builtin_labs")                                         \
  V(__BUILTIN_LDEXP, "__builtin_ldexp")                                       \
  V(__BUILTIN_LDEXPF, "__builtin_ldexpf")                                     \
  V(__BUILTIN_LDEXPL, "__builtin_ldexpl")                                     \
  V(__BUILTIN_LGAMMA, "__builtin_lgamma")                                     \
  V(__BUILTIN_LGAMMAF, "__builtin_lgammaf")                                   \
  V(__BUILTIN_LGAMMAL, "__builtin_lgammal")                                   \
  V(__BUILTIN_LLABS, "__builtin_llabs")                                       \
  V(__BUILTIN_LLRINT, "__builtin_llrint")                                     \
  V(__BUILTIN_LLRINTF, "__builtin_llrintf")                                   \
  V(__BUILTIN_LLRINTL, "__builtin_llrintl")                                   \
  V(__BUILTIN_LLROUND, "__builtin_llround")                                   \
  V(__BUILTIN_LLROUNDF, "__builtin_llroundf")                                 \
  V(__BUILTIN_LLROUNDL, "__builtin_llroundl")                                 \
  V(__BUILTIN_LOG, "__builtin_log")                                           \
  V(__BUILTIN_LOG10, "__builtin_log10")                                       \
  V(__BUILTIN_LOG10F, "__builtin_log10f")                                     \
  V(__BUILTIN_LOG10L, "__builtin_log10l")                                     \
  V(__BUILTIN_LOG1P, "__builtin_log1p")                                       \
  V(__BUILTIN_LOG1PF, "__builtin_log1pf")                                     \
  V(__BUILTIN_LOG1PL, "__builtin_log1pl")                                     \
  V(__BUILTIN_LOG2, "__builtin_log2")                                         \
  V(__BUILTIN_LOG2F, "__builtin_log2f")                                       \
  V(__BUILTIN_LOG2L, "__builtin_log2l")                                       \
  V(__BUILTIN_LOGB, "__builtin_logb")                                         \
  V(__BUILTIN_LOGBF, "__builtin_logbf")                                       \
  V(__BUILTIN_LOGBL, "__builtin_logbl")                                       \
  V(__BUILTIN_LOGF, "__builtin_logf")                                         \
  V(__BUILTIN_LOGL, "__builtin_logl")                                         \
  V(__BUILTIN_LRINT, "__builtin_lrint")                                       \
  V(__BUILTIN_LRINTF, "__builtin_lrintf")                                     \
  V(__BUILTIN_LRINTL, "__builtin_lrintl")                                     \
  V(__BUILTIN_LROUND, "__builtin_lround")                                     \
  V(__BUILTIN_LROUNDF, "__builtin_lroundf")                                   \
  V(__BUILTIN_LROUNDL, "__builtin_lroundl")                                   \
  V(__BUILTIN_MEMCCPY, "__builtin_memccpy")                                   \
  V(__BUILTIN_MEMCHR, "__builtin_memchr")                                     \
  V(__BUILTIN_MEMCMP, "__builtin_memcmp")                                     \
  V(__BUILTIN_MEMCPY, "__builtin_memcpy")                                     \
  V(__BUILTIN_MEMMOVE, "__builtin_memmove")                                   \
  V(__BUILTIN_MEMPCPY, "__builtin_mempcpy")                                   \
  V(__BUILTIN_MEMSET, "__builtin_memset")                                     \
  V(__BUILTIN_MODF, "__builtin_modf")                                         \
  V(__BUILTIN_MODFF, "__builtin_modff")                                       \
  V(__BUILTIN_MODFL, "__builtin_modfl")                                       \
  V(__BUILTIN_MUL_OVERFLOW, "__builtin_mul_overflow")                         \
  V(__BUILTIN_NAN, "__builtin_nan")                                           \
  V(__BUILTIN_NANF, "__builtin_nanf")                                         \
  V(__BUILTIN_NANL, "__builtin_nanl")                                         \
  V(__BUILTIN_NANS, "__builtin_nans")                                         \
  V(__BUILTIN_NANSF, "__builtin_nansf")                                       \
  V(__BUILTIN_NANSL, "__builtin_nansl")                                       \
  V(__BUILTIN_NEARBYINT, "__builtin_nearbyint")                               \
  V(__BUILTIN_NEARBYINTF, "__builtin_nearbyintf")                             \
  V(__BUILTIN_NEARBYINTL, "__builtin_nearbyintl")                             \
  V(__BUILTIN_NEXTAFTER, "__builtin_nextafter")                               \
  V(__BUILTIN_NEXTAFTERF, "__builtin_nextafterf")                             \
  V(__BUILTIN_NEXTAFTERL, "__builtin_nextafterl")                             \
  V(__BUILTIN_NEXTTOWARD, "__builtin_nexttoward")                             \
  V(__BUILTIN_NEXTTOWARDF, "__builtin_nexttowardf")                           \
  V(__BUILTIN_NEXTTOWARDL, "__builtin_nexttowardl")                           \
  V(__BUILTIN_OPERATOR_DELETE, "__builtin_operator_delete")                   \
  V(__BUILTIN_OPERATOR_NEW, "__builtin_operator_new")                         \
  V(__BUILTIN_PARITY, "__builtin_parity")                                     \
  V(__BUILTIN_PARITYL, "__builtin_parityl")                                   \
  V(__BUILTIN_PARITYLL, "__builtin_parityll")                                 \
  V(__BUILTIN_POPCOUNT, "__builtin_popcount")                                 \
  V(__BUILTIN_POPCOUNTG, "__builtin_popcountg")                               \
  V(__BUILTIN_POPCOUNTL, "__builtin_popcountl")                               \
  V(__BUILTIN_POPCOUNTLL, "__builtin_popcountll")                             \
  V(__BUILTIN_POW, "__builtin_pow")                                           \
  V(__BUILTIN_POWF, "__builtin_powf")                                         \
  V(__BUILTIN_POWL, "__builtin_powl")                                         \
  V(__BUILTIN_REDUCE_ADD, "__builtin_reduce_add")                             \
  V(__BUILTIN_REDUCE_AND, "__builtin_reduce_and")                             \
  V(__BUILTIN_REDUCE_MUL, "__builtin_reduce_mul")                             \
  V(__BUILTIN_REDUCE_OR, "__builtin_reduce_or")                               \
  V(__BUILTIN_REDUCE_XOR, "__builtin_reduce_xor")                             \
  V(__BUILTIN_REMAINDER, "__builtin_remainder")                               \
  V(__BUILTIN_REMAINDERF, "__builtin_remainderf")                             \
  V(__BUILTIN_REMAINDERL, "__builtin_remainderl")                             \
  V(__BUILTIN_REMQUO, "__builtin_remquo")                                     \
  V(__BUILTIN_REMQUOF, "__builtin_remquof")                                   \
  V(__BUILTIN_REMQUOL, "__builtin_remquol")                                   \
  V(__BUILTIN_RETURN_ADDRESS, "__builtin_return_address")                     \
  V(__BUILTIN_RINDEX, "__builtin_rindex")                                     \
  V(__BUILTIN_RINT, "__builtin_rint")                                         \
  V(__BUILTIN_RINTF, "__builtin_rintf")                                       \
  V(__BUILTIN_RINTL, "__builtin_rintl")                                       \
  V(__BUILTIN_ROUND, "__builtin_round")                                       \
  V(__BUILTIN_ROUNDEVEN, "__builtin_roundeven")                               \
  V(__BUILTIN_ROUNDEVENF, "__builtin_roundevenf")                             \
  V(__BUILTIN_ROUNDEVENL, "__builtin_roundevenl")                             \
  V(__BUILTIN_ROUNDF, "__builtin_roundf")                                     \
  V(__BUILTIN_ROUNDL, "__builtin_roundl")                                     \
  V(__BUILTIN_SADD_OVERFLOW, "__builtin_sadd_overflow")                       \
  V(__BUILTIN_SADDL_OVERFLOW, "__builtin_saddl_overflow")                     \
  V(__BUILTIN_SADDLL_OVERFLOW, "__builtin_saddll_overflow")                   \
  V(__BUILTIN_SCALBLN, "__builtin_scalbln")                                   \
  V(__BUILTIN_SCALBLNF, "__builtin_scalblnf")                                 \
  V(__BUILTIN_SCALBLNL, "__builtin_scalblnl")                                 \
  V(__BUILTIN_SCALBN, "__builtin_scalbn")                                     \
  V(__BUILTIN_SCALBNF, "__builtin_scalbnf")                                   \
  V(__BUILTIN_SCALBNL, "__builtin_scalbnl")                                   \
  V(__BUILTIN_SHUFFLEVECTOR, "__builtin_shufflevector")                       \
  V(__BUILTIN_SIGNBIT, "__builtin_signbit")                                   \
  V(__BUILTIN_SIN, "__builtin_sin")                                           \
  V(__BUILTIN_SINCOS, "__builtin_sincos")                                     \
  V(__BUILTIN_SINCOSF, "__builtin_sincosf")                                   \
  V(__BUILTIN_SINCOSL, "__builtin_sincosl")                                   \
  V(__BUILTIN_SINF, "__builtin_sinf")                                         \
  V(__BUILTIN_SINH, "__builtin_sinh")                                         \
  V(__BUILTIN_SINHF, "__builtin_sinhf")                                       \
  V(__BUILTIN_SINHL, "__builtin_sinhl")                                       \
  V(__BUILTIN_SINL, "__builtin_sinl")                                         \
  V(__BUILTIN_SMUL_OVERFLOW, "__builtin_smul_overflow")                       \
  V(__BUILTIN_SMULL_OVERFLOW, "__builtin_smull_overflow")                     \
  V(__BUILTIN_SMULLL_OVERFLOW, "__builtin_smulll_overflow")                   \
  V(__BUILTIN_SOURCE_LOCATION, "__builtin_source_location")                   \
  V(__BUILTIN_SQRT, "__builtin_sqrt")                                         \
  V(__BUILTIN_SQRTF, "__builtin_sqrtf")                                       \
  V(__BUILTIN_SQRTL, "__builtin_sqrtl")                                       \
  V(__BUILTIN_SSUB_OVERFLOW, "__builtin_ssub_overflow")                       \
  V(__BUILTIN_SSUBL_OVERFLOW, "__builtin_ssubl_overflow")                     \
  V(__BUILTIN_SSUBLL_OVERFLOW, "__builtin_ssubll_overflow")                   \
  V(__BUILTIN_STPCPY, "__builtin_stpcpy")                                     \
  V(__BUILTIN_STPNCPY, "__builtin_stpncpy")                                   \
  V(__BUILTIN_STRCASECMP, "__builtin_strcasecmp")                             \
  V(__BUILTIN_STRCAT, "__builtin_strcat")                                     \
  V(__BUILTIN_STRCHR, "__builtin_strchr")                                     \
  V(__BUILTIN_STRCMP, "__builtin_strcmp")                                     \
  V(__BUILTIN_STRCPY, "__builtin_strcpy")                                     \
  V(__BUILTIN_STRCSPN, "__builtin_strcspn")                                   \
  V(__BUILTIN_STRDUP, "__builtin_strdup")                                     \
  V(__BUILTIN_STRERROR, "__builtin_strerror")                                 \
  V(__BUILTIN_STRLCAT, "__builtin_strlcat")                                   \
  V(__BUILTIN_STRLCPY, "__builtin_strlcpy")                                   \
  V(__BUILTIN_STRLEN, "__builtin_strlen")                                     \
  V(__BUILTIN_STRNCASECMP, "__builtin_strncasecmp")                           \
  V(__BUILTIN_STRNCAT, "__builtin_strncat")                                   \
  V(__BUILTIN_STRNCMP, "__builtin_strncmp")                                   \
  V(__BUILTIN_STRNCPY, "__builtin_strncpy")                                   \
  V(__BUILTIN_STRNDUP, "__builtin_strndup")                                   \
  V(__BUILTIN_STRPBRK, "__builtin_strpbrk")                                   \
  V(__BUILTIN_STRRCHR, "__builtin_strrchr")                                   \
  V(__BUILTIN_STRSPN, "__builtin_strspn")                                     \
  V(__BUILTIN_STRSTR, "__builtin_strstr")                                     \
  V(__BUILTIN_STRTOD, "__builtin_strtod")                                     \
  V(__BUILTIN_STRTOF, "__builtin_strtof")                                     \
  V(__BUILTIN_STRTOK, "__builtin_strtok")                                     \
  V(__BUILTIN_STRTOL, "__builtin_strtol")                                     \
  V(__BUILTIN_STRTOLD, "__builtin_strtold")                                   \
  V(__BUILTIN_STRTOLL, "__builtin_strtoll")                                   \
  V(__BUILTIN_STRTOUL, "__builtin_strtoul")                                   \
  V(__BUILTIN_STRTOULL, "__builtin_strtoull")                                 \
  V(__BUILTIN_STRXFRM, "__builtin_strxfrm")                                   \
  V(__BUILTIN_SUB_OVERFLOW, "__builtin_sub_overflow")                         \
  V(__BUILTIN_SUBC, "__builtin_subc")                                         \
  V(__BUILTIN_SUBCB, "__builtin_subcb")                                       \
  V(__BUILTIN_SUBCL, "__builtin_subcl")                                       \
  V(__BUILTIN_SUBCLL, "__builtin_subcll")                                     \
  V(__BUILTIN_SUBCS, "__builtin_subcs")                                       \
  V(__BUILTIN_TAN, "__builtin_tan")                                           \
  V(__BUILTIN_TANF, "__builtin_tanf")                                         \
  V(__BUILTIN_TANH, "__builtin_tanh")                                         \
  V(__BUILTIN_TANHF, "__builtin_tanhf")                                       \
  V(__BUILTIN_TANHL, "__builtin_tanhl")                                       \
  V(__BUILTIN_TANL, "__builtin_tanl")                                         \
  V(__BUILTIN_TGAMMA, "__builtin_tgamma")                                     \
  V(__BUILTIN_TGAMMAF, "__builtin_tgammaf")                                   \
  V(__BUILTIN_TGAMMAL, "__builtin_tgammal")                                   \
  V(__BUILTIN_THREAD_POINTER, "__builtin_thread_pointer")                     \
  V(__BUILTIN_TOLOWER, "__builtin_tolower")                                   \
  V(__BUILTIN_TOUPPER, "__builtin_toupper")                                   \
  V(__BUILTIN_TRAP, "__builtin_trap")                                         \
  V(__BUILTIN_TRUNC, "__builtin_trunc")                                       \
  V(__BUILTIN_TRUNCF, "__builtin_truncf")                                     \
  V(__BUILTIN_TRUNCL, "__builtin_truncl")                                     \
  V(__BUILTIN_UADD_OVERFLOW, "__builtin_uadd_overflow")                       \
  V(__BUILTIN_UADDL_OVERFLOW, "__builtin_uaddl_overflow")                     \
  V(__BUILTIN_UADDLL_OVERFLOW, "__builtin_uaddll_overflow")                   \
  V(__BUILTIN_UMUL_OVERFLOW, "__builtin_umul_overflow")                       \
  V(__BUILTIN_UMULL_OVERFLOW, "__builtin_umull_overflow")                     \
  V(__BUILTIN_UMULLL_OVERFLOW, "__builtin_umulll_overflow")                   \
  V(__BUILTIN_UNREACHABLE, "__builtin_unreachable")                           \
  V(__BUILTIN_USUB_OVERFLOW, "__builtin_usub_overflow")                       \
  V(__BUILTIN_USUBL_OVERFLOW, "__builtin_usubl_overflow")                     \
  V(__BUILTIN_USUBLL_OVERFLOW, "__builtin_usubll_overflow")                   \
  V(__BUILTIN_VA_COPY, "__builtin_va_copy")                                   \
  V(__BUILTIN_VA_END, "__builtin_va_end")                                     \
  V(__BUILTIN_VA_START, "__builtin_va_start")                                 \
  V(__BUILTIN_VSNPRINTF, "__builtin_vsnprintf")                               \
  V(__BUILTIN_WCSCHR, "__builtin_wcschr")                                     \
  V(__BUILTIN_WCSCMP, "__builtin_wcscmp")                                     \
  V(__BUILTIN_WCSLEN, "__builtin_wcslen")                                     \
  V(__BUILTIN_WCSNCMP, "__builtin_wcsncmp")                                   \
  V(__BUILTIN_WMEMCHR, "__builtin_wmemchr")                                   \
  V(__BUILTIN_WMEMCMP, "__builtin_wmemcmp")                                   \
  V(__BUILTIN_WMEMCPY, "__builtin_wmemcpy")                                   \
  V(__BUILTIN_WMEMMOVE, "__builtin_wmemmove")                                 \
  V(__C11_ATOMIC_COMPARE_EXCHANGE_STRONG,                                     \
    "__c11_atomic_compare_exchange_strong")                                   \
  V(__C11_ATOMIC_COMPARE_EXCHANGE_WEAK, "__c11_atomic_compare_exchange_weak") \
  V(__C11_ATOMIC_EXCHANGE, "__c11_atomic_exchange")                           \
  V(__C11_ATOMIC_FETCH_ADD, "__c11_atomic_fetch_add")                         \
  V(__C11_ATOMIC_FETCH_AND, "__c11_atomic_fetch_and")                         \
  V(__C11_ATOMIC_FETCH_NAND, "__c11_atomic_fetch_nand")                       \
  V(__C11_ATOMIC_FETCH_OR, "__c11_atomic_fetch_or")                           \
  V(__C11_ATOMIC_FETCH_SUB, "__c11_atomic_fetch_sub")                         \
  V(__C11_ATOMIC_FETCH_XOR, "__c11_atomic_fetch_xor")                         \
  V(__C11_ATOMIC_INIT, "__c11_atomic_init")                                   \
  V(__C11_ATOMIC_IS_LOCK_FREE, "__c11_atomic_is_lock_free")                   \
  V(__C11_ATOMIC_LOAD, "__c11_atomic_load")                                   \
  V(__C11_ATOMIC_SIGNAL_FENCE, "__c11_atomic_signal_fence")                   \
  V(__C11_ATOMIC_STORE, "__c11_atomic_store")                                 \
  V(__C11_ATOMIC_THREAD_FENCE, "__c11_atomic_thread_fence")                   \
  V(__SYNC_ADD_AND_FETCH, "__sync_add_and_fetch")                             \
  V(__SYNC_AND_AND_FETCH, "__sync_and_and_fetch")                             \
  V(__SYNC_BOOL_COMPARE_AND_SWAP, "__sync_bool_compare_and_swap")             \
  V(__SYNC_FETCH_AND_ADD, "__sync_fetch_and_add")                             \
  V(__SYNC_FETCH_AND_AND, "__sync_fetch_and_and")                             \
  V(__SYNC_FETCH_AND_NAND, "__sync_fetch_and_nand")                           \
  V(__SYNC_FETCH_AND_OR, "__sync_fetch_and_or")                               \
  V(__SYNC_FETCH_AND_SUB, "__sync_fetch_and_sub")                             \
  V(__SYNC_FETCH_AND_XOR, "__sync_fetch_and_xor")                             \
  V(__SYNC_LOCK_RELEASE, "__sync_lock_release")                               \
  V(__SYNC_LOCK_TEST_AND_SET, "__sync_lock_test_and_set")                     \
  V(__SYNC_NAND_AND_FETCH, "__sync_nand_and_fetch")                           \
  V(__SYNC_OR_AND_FETCH, "__sync_or_and_fetch")                               \
  V(__SYNC_SUB_AND_FETCH, "__sync_sub_and_fetch")                             \
  V(__SYNC_SYNCHRONIZE, "__sync_synchronize")                                 \
  V(__SYNC_VAL_COMPARE_AND_SWAP, "__sync_val_compare_and_swap")               \
  V(__SYNC_XOR_AND_FETCH, "__sync_xor_and_fetch")

#define FOR_EACH_BUILTIN_KEYWORD_OPERATOR(V)            \
  V(__BUILTIN_BIT_CAST, "__builtin_bit_cast")           \
  V(__BUILTIN_CONVERTVECTOR, "__builtin_convertvector") \
  V(__BUILTIN_OFFSETOF, "__builtin_offsetof")           \
  V(__BUILTIN_VA_ARG, "__builtin_va_arg")               \
  V(__UNDERLYING_TYPE, "__underlying_type")

#define FOR_EACH_SVE_TYPE(V)          \
  V(__SVBFLOAT16_T, "__SVBfloat16_t") \
  V(__SVBOOL_T, "__SVBool_t")         \
  V(__SVCOUNT_T, "__SVCount_t")       \
  V(__SVFLOAT16_T, "__SVFloat16_t")   \
  V(__SVFLOAT32_T, "__SVFloat32_t")   \
  V(__SVFLOAT64_T, "__SVFloat64_t")   \
  V(__SVINT16_T, "__SVInt16_t")       \
  V(__SVINT32_T, "__SVInt32_t")       \
  V(__SVINT64_T, "__SVInt64_t")       \
  V(__SVINT8_T, "__SVInt8_t")         \
  V(__SVMFLOAT8_T, "__SVMfloat8_t")   \
  V(__SVUINT16_T, "__SVUint16_t")     \
  V(__SVUINT32_T, "__SVUint32_t")     \
  V(__SVUINT64_T, "__SVUint64_t")     \
  V(__SVUINT8_T, "__SVUint8_t")

#define FOR_EACH_BUILTIN_TEMPLATE(V)            \
  V(__MAKE_INTEGER_SEQ, "__make_integer_seq")   \
  V(__TYPE_PACK_ELEMENT, "__type_pack_element") \
  V(__BUILTIN_COMMON_TYPE, "__builtin_common_type")

#define FOR_EACH_WELL_KNOWN_NAME(V)                                           \
  V(STD, "std")                                                               \
  V(ALIGN_VAL_T, "align_val_t")                                               \
  V(BYTE, "byte")                                                             \
  V(DESTROYING_DELETE_T, "destroying_delete_t")                               \
  V(INITIALIZER_LIST, "initializer_list")                                     \
  V(NOTHROW_T, "nothrow_t")                                                   \
  V(PARTIAL_ORDERING, "partial_ordering")                                     \
  V(REFERENCE_WRAPPER, "reference_wrapper")                                   \
  V(SOURCE_LOCATION, "source_location")                                       \
  V(STRONG_ORDERING, "strong_ordering")                                       \
  V(TUPLE_ELEMENT, "tuple_element")                                           \
  V(TUPLE_SIZE, "tuple_size")                                                 \
  V(TYPE_INFO, "type_info")                                                   \
  V(WEAK_ORDERING, "weak_ordering")                                           \
  V(EQUAL, "equal")                                                           \
  V(EQUIVALENT, "equivalent")                                                 \
  V(GREATER, "greater")                                                       \
  V(LESS, "less")                                                             \
  V(UNORDERED, "unordered")                                                   \
  V(__FUNC__, "__func__")                                                     \
  V(__FUNCTION__, "__FUNCTION__")                                             \
  V(__PRETTY_FUNCTION__, "__PRETTY_FUNCTION__")                               \
  V(META, "meta")                                                             \
  V(DEALIAS, "dealias")                                                       \
  V(IS_TYPE, "is_type")                                                       \
  V(IS_TYPE_ALIAS, "is_type_alias")                                           \
  V(IS_INTEGRAL_TYPE, "is_integral_type")                                     \
  V(IS_VOID_TYPE, "is_void_type")                                             \
  V(IS_NULL_POINTER_TYPE, "is_null_pointer_type")                             \
  V(IS_FLOATING_POINT_TYPE, "is_floating_point_type")                         \
  V(IS_ARRAY_TYPE, "is_array_type")                                           \
  V(IS_POINTER_TYPE, "is_pointer_type")                                       \
  V(IS_LVALUE_REFERENCE_TYPE, "is_lvalue_reference_type")                     \
  V(IS_RVALUE_REFERENCE_TYPE, "is_rvalue_reference_type")                     \
  V(IS_MEMBER_OBJECT_POINTER_TYPE, "is_member_object_pointer_type")           \
  V(IS_MEMBER_FUNCTION_POINTER_TYPE, "is_member_function_pointer_type")       \
  V(IS_ENUM_TYPE, "is_enum_type")                                             \
  V(IS_UNION_TYPE, "is_union_type")                                           \
  V(IS_CLASS_TYPE, "is_class_type")                                           \
  V(IS_FUNCTION_TYPE, "is_function_type")                                     \
  V(IS_REFLECTION_TYPE, "is_reflection_type")                                 \
  V(IS_REFERENCE_TYPE, "is_reference_type")                                   \
  V(IS_ARITHMETIC_TYPE, "is_arithmetic_type")                                 \
  V(IS_FUNDAMENTAL_TYPE, "is_fundamental_type")                               \
  V(IS_OBJECT_TYPE, "is_object_type")                                         \
  V(IS_SCALAR_TYPE, "is_scalar_type")                                         \
  V(IS_COMPOUND_TYPE, "is_compound_type")                                     \
  V(IS_MEMBER_POINTER_TYPE, "is_member_pointer_type")                         \
  V(IS_CONST_TYPE, "is_const_type")                                           \
  V(IS_VOLATILE_TYPE, "is_volatile_type")                                     \
  V(REMOVE_CONST, "remove_const")                                             \
  V(REMOVE_VOLATILE, "remove_volatile")                                       \
  V(REMOVE_CV, "remove_cv")                                                   \
  V(ADD_CONST, "add_const")                                                   \
  V(ADD_VOLATILE, "add_volatile")                                             \
  V(ADD_CV, "add_cv")                                                         \
  V(REMOVE_REFERENCE, "remove_reference")                                     \
  V(ADD_LVALUE_REFERENCE, "add_lvalue_reference")                             \
  V(ADD_RVALUE_REFERENCE, "add_rvalue_reference")                             \
  V(IS_TRIVIALLY_COPYABLE_TYPE, "is_trivially_copyable_type")                 \
  V(IS_STANDARD_LAYOUT_TYPE, "is_standard_layout_type")                       \
  V(IS_EMPTY_TYPE, "is_empty_type")                                           \
  V(IS_POLYMORPHIC_TYPE, "is_polymorphic_type")                               \
  V(IS_ABSTRACT_TYPE, "is_abstract_type")                                     \
  V(IS_FINAL_TYPE, "is_final_type")                                           \
  V(IS_AGGREGATE_TYPE, "is_aggregate_type")                                   \
  V(IS_SIGNED_TYPE, "is_signed_type")                                         \
  V(IS_UNSIGNED_TYPE, "is_unsigned_type")                                     \
  V(IS_BOUNDED_ARRAY_TYPE, "is_bounded_array_type")                           \
  V(IS_UNBOUNDED_ARRAY_TYPE, "is_unbounded_array_type")                       \
  V(IS_SCOPED_ENUM_TYPE, "is_scoped_enum_type")                               \
  V(IS_DESTRUCTIBLE_TYPE, "is_destructible_type")                             \
  V(IS_TRIVIALLY_DESTRUCTIBLE_TYPE, "is_trivially_destructible_type")         \
  V(IS_NOTHROW_DESTRUCTIBLE_TYPE, "is_nothrow_destructible_type")             \
  V(HAS_VIRTUAL_DESTRUCTOR, "has_virtual_destructor")                         \
  V(MAKE_SIGNED, "make_signed")                                               \
  V(MAKE_UNSIGNED, "make_unsigned")                                           \
  V(REMOVE_EXTENT, "remove_extent")                                           \
  V(REMOVE_ALL_EXTENTS, "remove_all_extents")                                 \
  V(REMOVE_POINTER, "remove_pointer")                                         \
  V(ADD_POINTER, "add_pointer")                                               \
  V(REMOVE_CVREF, "remove_cvref")                                             \
  V(DECAY, "decay")                                                           \
  V(UNDERLYING_TYPE, "underlying_type")                                       \
  V(IS_SAME_TYPE, "is_same_type")                                             \
  V(IS_BASE_OF_TYPE, "is_base_of_type")                                       \
  V(IS_VIRTUAL_BASE_OF_TYPE, "is_virtual_base_of_type")                       \
  V(IS_CONVERTIBLE_TYPE, "is_convertible_type")                               \
  V(IS_ASSIGNABLE_TYPE, "is_assignable_type")                                 \
  V(IS_TRIVIALLY_ASSIGNABLE_TYPE, "is_trivially_assignable_type")             \
  V(IS_NOTHROW_ASSIGNABLE_TYPE, "is_nothrow_assignable_type")                 \
  V(REFERENCE_CONSTRUCTS_FROM_TEMPORARY,                                      \
    "reference_constructs_from_temporary")                                    \
  V(REFERENCE_CONVERTS_FROM_TEMPORARY, "reference_converts_from_temporary")   \
  V(RANK, "rank")                                                             \
  V(EXTENT, "extent")                                                         \
  V(IS_DEFAULT_CONSTRUCTIBLE_TYPE, "is_default_constructible_type")           \
  V(IS_COPY_CONSTRUCTIBLE_TYPE, "is_copy_constructible_type")                 \
  V(IS_MOVE_CONSTRUCTIBLE_TYPE, "is_move_constructible_type")                 \
  V(IS_TRIVIALLY_DEFAULT_CONSTRUCTIBLE_TYPE,                                  \
    "is_trivially_default_constructible_type")                                \
  V(IS_TRIVIALLY_COPY_CONSTRUCTIBLE_TYPE,                                     \
    "is_trivially_copy_constructible_type")                                   \
  V(IS_TRIVIALLY_MOVE_CONSTRUCTIBLE_TYPE,                                     \
    "is_trivially_move_constructible_type")                                   \
  V(IS_NOTHROW_DEFAULT_CONSTRUCTIBLE_TYPE,                                    \
    "is_nothrow_default_constructible_type")                                  \
  V(IS_NOTHROW_COPY_CONSTRUCTIBLE_TYPE, "is_nothrow_copy_constructible_type") \
  V(IS_NOTHROW_MOVE_CONSTRUCTIBLE_TYPE, "is_nothrow_move_constructible_type") \
  V(IS_COPY_ASSIGNABLE_TYPE, "is_copy_assignable_type")                       \
  V(IS_MOVE_ASSIGNABLE_TYPE, "is_move_assignable_type")                       \
  V(IS_TRIVIALLY_COPY_ASSIGNABLE_TYPE, "is_trivially_copy_assignable_type")   \
  V(IS_TRIVIALLY_MOVE_ASSIGNABLE_TYPE, "is_trivially_move_assignable_type")   \
  V(IS_NOTHROW_COPY_ASSIGNABLE_TYPE, "is_nothrow_copy_assignable_type")       \
  V(IS_NOTHROW_MOVE_ASSIGNABLE_TYPE, "is_nothrow_move_assignable_type")       \
  V(TYPE_OF, "type_of")                                                       \
  V(IS_NAMESPACE, "is_namespace")                                             \
  V(IS_NAMESPACE_ALIAS, "is_namespace_alias")                                 \
  V(IS_VARIABLE, "is_variable")                                               \
  V(IS_FUNCTION, "is_function")                                               \
  V(IS_ENUMERATOR, "is_enumerator")                                           \
  V(IS_TEMPLATE, "is_template")                                               \
  V(IS_FUNCTION_TEMPLATE, "is_function_template")                             \
  V(IS_VARIABLE_TEMPLATE, "is_variable_template")                             \
  V(IS_CLASS_TEMPLATE, "is_class_template")                                   \
  V(IS_ALIAS_TEMPLATE, "is_alias_template")                                   \
  V(IS_CONCEPT, "is_concept")                                                 \
  V(IS_NONSTATIC_DATA_MEMBER, "is_nonstatic_data_member")                     \
  V(IS_BIT_FIELD, "is_bit_field")                                             \
  V(IS_MUTABLE_MEMBER, "is_mutable_member")                                   \
  V(HAS_DEFAULT_MEMBER_INITIALIZER, "has_default_member_initializer")         \
  V(RETURN_TYPE_OF, "return_type_of")                                         \
  V(IS_STRUCTURED_BINDING, "is_structured_binding")                           \
  V(HAS_UNIQUE_OBJECT_REPRESENTATIONS, "has_unique_object_representations")   \
  V(IS_NOTHROW_CONVERTIBLE_TYPE, "is_nothrow_convertible_type")               \
  V(UNWRAP_REFERENCE, "unwrap_reference")                                     \
  V(UNWRAP_REF_DECAY, "unwrap_ref_decay")                                     \
  V(IS_STRUCTURAL_TYPE, "is_structural_type")                                 \
  V(IS_IMPLICIT_LIFETIME_TYPE, "is_implicit_lifetime_type")                   \
  V(IS_LAYOUT_COMPATIBLE_TYPE, "is_layout_compatible_type")                   \
  V(IS_POINTER_INTERCONVERTIBLE_BASE_OF_TYPE,                                 \
    "is_pointer_interconvertible_base_of_type")                               \
  V(IS_SWAPPABLE_WITH_TYPE, "is_swappable_with_type")                         \
  V(IS_SWAPPABLE_TYPE, "is_swappable_type")                                   \
  V(IS_NOTHROW_SWAPPABLE_WITH_TYPE, "is_nothrow_swappable_with_type")         \
  V(IS_NOTHROW_SWAPPABLE_TYPE, "is_nothrow_swappable_type")                   \
  V(PARAMETERS_OF, "parameters_of")                                           \
  V(IS_FUNCTION_PARAMETER, "is_function_parameter")                           \
  V(IS_EXPLICIT_OBJECT_PARAMETER, "is_explicit_object_parameter")             \
  V(VARIABLE_OF, "variable_of")                                               \
  V(HAS_DEFAULT_ARGUMENT, "has_default_argument")                             \
  V(IS_PUBLIC, "is_public")                                                   \
  V(IS_PROTECTED, "is_protected")                                             \
  V(IS_PRIVATE, "is_private")                                                 \
  V(IS_VIRTUAL, "is_virtual")                                                 \
  V(IS_PURE_VIRTUAL, "is_pure_virtual")                                       \
  V(IS_OVERRIDE, "is_override")                                               \
  V(IS_FINAL, "is_final")                                                     \
  V(IS_DELETED, "is_deleted")                                                 \
  V(IS_DEFAULTED, "is_defaulted")                                             \
  V(IS_USER_PROVIDED, "is_user_provided")                                     \
  V(IS_USER_DECLARED, "is_user_declared")                                     \
  V(IS_EXPLICIT, "is_explicit")                                               \
  V(IS_NOEXCEPT, "is_noexcept")                                               \
  V(IS_CONST, "is_const")                                                     \
  V(IS_VOLATILE, "is_volatile")                                               \
  V(IS_LVALUE_REFERENCE_QUALIFIED, "is_lvalue_reference_qualified")           \
  V(IS_RVALUE_REFERENCE_QUALIFIED, "is_rvalue_reference_qualified")           \
  V(HAS_STATIC_STORAGE_DURATION, "has_static_storage_duration")               \
  V(HAS_THREAD_STORAGE_DURATION, "has_thread_storage_duration")               \
  V(HAS_AUTOMATIC_STORAGE_DURATION, "has_automatic_storage_duration")         \
  V(IS_CONVERSION_FUNCTION, "is_conversion_function")                         \
  V(IS_OPERATOR_FUNCTION, "is_operator_function")                             \
  V(IS_LITERAL_OPERATOR, "is_literal_operator")                               \
  V(IS_SPECIAL_MEMBER_FUNCTION, "is_special_member_function")                 \
  V(IS_CONSTRUCTOR, "is_constructor")                                         \
  V(IS_DEFAULT_CONSTRUCTOR, "is_default_constructor")                         \
  V(IS_COPY_CONSTRUCTOR, "is_copy_constructor")                               \
  V(IS_MOVE_CONSTRUCTOR, "is_move_constructor")                               \
  V(IS_ASSIGNMENT, "is_assignment")                                           \
  V(IS_COPY_ASSIGNMENT, "is_copy_assignment")                                 \
  V(IS_MOVE_ASSIGNMENT, "is_move_assignment")                                 \
  V(IS_DESTRUCTOR, "is_destructor")                                           \
  V(IS_VARARG_FUNCTION, "is_vararg_function")                                 \
  V(IS_CONVERSION_FUNCTION_TEMPLATE, "is_conversion_function_template")       \
  V(IS_OPERATOR_FUNCTION_TEMPLATE, "is_operator_function_template")           \
  V(IS_LITERAL_OPERATOR_TEMPLATE, "is_literal_operator_template")             \
  V(IS_CONSTRUCTOR_TEMPLATE, "is_constructor_template")                       \
  V(IS_CLASS_MEMBER, "is_class_member")                                       \
  V(IS_NAMESPACE_MEMBER, "is_namespace_member")                               \
  V(IS_STATIC_MEMBER, "is_static_member")                                     \
  V(IS_BASE, "is_base")                                                       \
  V(HAS_PARENT, "has_parent")                                                 \
  V(HAS_TEMPLATE_ARGUMENTS, "has_template_arguments")                         \
  V(IS_STRING_LITERAL, "is_string_literal")                                   \
  V(TEMPLATE_OF, "template_of")                                               \
  V(IS_COMPLETE_TYPE, "is_complete_type")                                     \
  V(IS_ENUMERABLE_TYPE, "is_enumerable_type")                                 \
  V(ENUMERATORS_OF, "enumerators_of")                                         \
  V(PARENT_OF, "parent_of")                                                   \
  V(SIZE_OF, "size_of")                                                       \
  V(ALIGNMENT_OF, "alignment_of")                                             \
  V(BIT_SIZE_OF, "bit_size_of")                                               \
  V(OFFSET_OF, "offset_of")                                                   \
  V(OPERATOR_OF, "operator_of")                                               \
  V(SYMBOL_OF, "symbol_of")                                                   \
  V(U8SYMBOL_OF, "u8symbol_of")                                               \
  V(DISPLAY_STRING_OF, "display_string_of")                                   \
  V(U8DISPLAY_STRING_OF, "u8display_string_of")                               \
  V(CURRENT_FUNCTION, "current_function")                                     \
  V(CURRENT_CLASS, "current_class")                                           \
  V(CURRENT_NAMESPACE, "current_namespace")                                   \
  V(CURRENT, "current")                                                       \
  V(VIA, "via")                                                               \
  V(IS_ACCESSIBLE, "is_accessible")                                           \
  V(HAS_INACCESSIBLE_NONSTATIC_DATA_MEMBERS,                                  \
    "has_inaccessible_nonstatic_data_members")                                \
  V(HAS_INACCESSIBLE_BASES, "has_inaccessible_bases")                         \
  V(HAS_INACCESSIBLE_SUBOBJECTS, "has_inaccessible_subobjects")               \
  V(BASES_OF, "bases_of")                                                     \
  V(STATIC_DATA_MEMBERS_OF, "static_data_members_of")                         \
  V(NONSTATIC_DATA_MEMBERS_OF, "nonstatic_data_members_of")                   \
  V(SUBOBJECTS_OF, "subobjects_of")                                           \
  V(MEMBERS_OF, "members_of")                                                 \
  V(TEMPLATE_ARGUMENTS_OF, "template_arguments_of")                           \
  V(REFLECT_CONSTANT, "reflect_constant")                                     \
  V(REFLECT_OBJECT, "reflect_object")                                         \
  V(REFLECT_FUNCTION, "reflect_function")                                     \
  V(OBJECT_OF, "object_of")                                                   \
  V(IS_VALUE, "is_value")                                                     \
  V(IS_OBJECT, "is_object")                                                   \
  V(HAS_IDENTIFIER, "has_identifier")                                         \
  V(IDENTIFIER_OF, "identifier_of")                                           \
  V(U8IDENTIFIER_OF, "u8identifier_of")                                       \
  V(SOURCE_LOCATION_OF, "source_location_of")                                 \
  V(HAS_INTERNAL_LINKAGE, "has_internal_linkage")                             \
  V(HAS_MODULE_LINKAGE, "has_module_linkage")                                 \
  V(HAS_EXTERNAL_LINKAGE, "has_external_linkage")                             \
  V(HAS_C_LANGUAGE_LINKAGE, "has_c_language_linkage")                         \
  V(HAS_LINKAGE, "has_linkage")                                               \
  V(CAN_SUBSTITUTE, "can_substitute")                                         \
  V(SUBSTITUTE, "substitute")                                                 \
  V(EXTRACT, "extract")                                                       \
  V(CONSTANT_OF, "constant_of")                                               \
  V(REFLECT_CONSTANT_ARRAY, "reflect_constant_array")                         \
  V(REFLECT_CONSTANT_STRING, "reflect_constant_string")                       \
  V(IS_CONSTRUCTIBLE_TYPE, "is_constructible_type")                           \
  V(IS_TRIVIALLY_CONSTRUCTIBLE_TYPE, "is_trivially_constructible_type")       \
  V(IS_NOTHROW_CONSTRUCTIBLE_TYPE, "is_nothrow_constructible_type")           \
  V(IS_INVOCABLE_TYPE, "is_invocable_type")                                   \
  V(IS_INVOCABLE_R_TYPE, "is_invocable_r_type")                               \
  V(IS_NOTHROW_INVOCABLE_TYPE, "is_nothrow_invocable_type")                   \
  V(IS_NOTHROW_INVOCABLE_R_TYPE, "is_nothrow_invocable_r_type")               \
  V(IS_INVOCABLE, "is_invocable")                                             \
  V(IS_INVOCABLE_R, "is_invocable_r")                                         \
  V(IS_NOTHROW_INVOCABLE, "is_nothrow_invocable")                             \
  V(IS_NOTHROW_INVOCABLE_R, "is_nothrow_invocable_r")                         \
  V(INVOKE_RESULT, "invoke_result")                                           \
  V(COMMON_TYPE, "common_type")                                               \
  V(COMMON_REFERENCE, "common_reference")                                     \
  V(VARIANT_SIZE, "variant_size")                                             \
  V(VARIANT_ALTERNATIVE, "variant_alternative")                               \
  V(ARRAY, "array")                                                           \
  V(TYPE_ORDER, "type_order")                                                 \
  V(EXCEPTION, "exception")                                                   \
  V(_S_EXCEPTION_CVT_TO_UTF8, "_S_exception_cvt_to_utf8")                     \
  V(_S_EXCEPTION_CVT_FROM_UTF8, "_S_exception_cvt_from_utf8")                 \
  V(DATA_MEMBER_SPEC, "data_member_spec")                                     \
  V(IS_DATA_MEMBER_SPEC, "is_data_member_spec")                               \
  V(DEFINE_AGGREGATE, "define_aggregate")

#define FOR_EACH_TOKEN_ALIAS(V)    \
  V(RESTRICT, __RESTRICT__)        \
  V(__AUTO_TYPE, AUTO)             \
  V(__ALIGNOF__, ALIGNOF)          \
  V(__ALIGNOF, ALIGNOF)            \
  V(__ASM__, ASM)                  \
  V(__ASM, ASM)                    \
  V(__ATTRIBUTE, __ATTRIBUTE__)    \
  V(__DECLTYPE__, DECLTYPE)        \
  V(__DECLTYPE, DECLTYPE)          \
  V(__INLINE__, INLINE)            \
  V(__INLINE, INLINE)              \
  V(__RESTRICT, __RESTRICT__)      \
  V(__SIGNED, SIGNED)              \
  V(__SIGNED__, SIGNED)            \
  V(__TYPEOF__, TYPEOF)            \
  V(__TYPEOF, TYPEOF)              \
  V(__VOLATILE__, VOLATILE)        \
  V(__VOLATILE, VOLATILE)          \
  V(_ALIGNOF, ALIGNOF)             \
  V(_ASM, ASM)                     \
  V(_BOOL, BOOL)                   \
  V(_STATIC_ASSERT, STATIC_ASSERT) \
  V(_THREAD_LOCAL, THREAD_LOCAL)   \
  V(AND_EQ, AMP_EQUAL)             \
  V(AND, AMP_AMP)                  \
  V(BITAND, AMP)                   \
  V(BITOR, BAR)                    \
  V(COMPL, TILDE)                  \
  V(NOT_EQ, EXCLAIM_EQUAL)         \
  V(NOT, EXCLAIM)                  \
  V(OR_EQ, BAR_EQUAL)              \
  V(OR, BAR_BAR)                   \
  V(XOR_EQ, CARET_EQUAL)           \
  V(XOR, CARET)

#define FOR_EACH_TOKEN_ALIAS_SPELLING(V) \
  V("restrict")                          \
  V("__auto_type")                       \
  V("__alignof__")                       \
  V("__alignof")                         \
  V("__asm__")                           \
  V("__asm")                             \
  V("__attribute")                       \
  V("__decltype__")                      \
  V("__decltype")                        \
  V("__inline__")                        \
  V("__inline")                          \
  V("__restrict")                        \
  V("__signed")                          \
  V("__signed__")                        \
  V("__typeof__")                        \
  V("__typeof")                          \
  V("__volatile__")                      \
  V("__volatile")                        \
  V("_Alignof")                          \
  V("_asm")                              \
  V("_Bool")                             \
  V("_Static_assert")                    \
  V("_Thread_local")                     \
  V("and_eq")                            \
  V("and")                               \
  V("bitand")                            \
  V("bitor")                             \
  V("compl")                             \
  V("not_eq")                            \
  V("not")                               \
  V("or_eq")                             \
  V("or")                                \
  V("xor_eq")                            \
  V("xor")

#define FOR_EACH_ALIASED_TOKEN(V) \
  V(__RESTRICT__)                 \
  V(AUTO)                         \
  V(ALIGNOF)                      \
  V(ASM)                          \
  V(__ATTRIBUTE__)                \
  V(DECLTYPE)                     \
  V(INLINE)                       \
  V(SIGNED)                       \
  V(TYPEOF)                       \
  V(VOLATILE)                     \
  V(BOOL)                         \
  V(STATIC_ASSERT)                \
  V(THREAD_LOCAL)                 \
  V(AMP_EQUAL)                    \
  V(AMP_AMP)                      \
  V(AMP)                          \
  V(BAR)                          \
  V(TILDE)                        \
  V(EXCLAIM_EQUAL)                \
  V(EXCLAIM)                      \
  V(BAR_EQUAL)                    \
  V(BAR_BAR)                      \
  V(CARET_EQUAL)                  \
  V(CARET)

#define FOR_EACH_TOKEN(V) \
  FOR_EACH_BASE_TOKEN(V)  \
  FOR_EACH_OPERATOR(V)    \
  FOR_EACH_KEYWORD(V)

// clang-format off
#define TOKEN_ENUM(tk, _) T_##tk,
#define TOKEN_ALIAS_ENUM(tk, other) T_##tk = T_##other,
enum class TokenKind : std::uint8_t {
  FOR_EACH_TOKEN(TOKEN_ENUM)
  FOR_EACH_TOKEN_ALIAS(TOKEN_ALIAS_ENUM)
};

enum class BuiltinTypeTraitKind {
  T_NONE,
  FOR_EACH_BUILTIN_TYPE_TRAIT(TOKEN_ENUM)
};

enum class UnaryBuiltinTypeKind {
  T_NONE,
  FOR_EACH_UNARY_BUILTIN_TYPE_TRAIT(TOKEN_ENUM)
};

enum class BinaryBuiltinTypeKind {
  T_NONE,
  FOR_EACH_BINARY_BUILTIN_TYPE_TRAIT(TOKEN_ENUM)
};

enum class BuiltinFunctionKind {
  T_NONE,
  FOR_EACH_BUILTIN_FUNCTION(TOKEN_ENUM)
};

// True when a non-constant-folded call to this builtin lowers to the C
// library function of the same name (see Token::spell(BuiltinFunctionKind)).
// Defined in builtins_typechecker-priv.h, generated from builtins.json's
// `libcall` entries.
[[nodiscard]] auto isBuiltinLibcall(BuiltinFunctionKind kind) -> bool;

[[nodiscard]] auto builtinLibcallOperator(BuiltinFunctionKind kind)
    -> TokenKind;

enum class SveTypeKind {
  FOR_EACH_SVE_TYPE(TOKEN_ENUM)
};

enum class BuiltinTemplateKind {
  T_NONE,
  FOR_EACH_BUILTIN_TEMPLATE(TOKEN_ENUM)
};

enum class WellKnownName {
  T_NONE,
  FOR_EACH_WELL_KNOWN_NAME(TOKEN_ENUM)
};

#undef TOKEN_ENUM
#undef TOKEN_ALIAS_ENUM
// clang-format on

[[nodiscard]] inline auto is_keyword(TokenKind tk) -> bool {
  return tk >= TokenKind::T__ALIGNAS && tk <= TokenKind::T_WHILE;
}

[[nodiscard]] inline auto get_underlying_binary_op(TokenKind op) -> TokenKind {
  switch (op) {
    case TokenKind::T_STAR_EQUAL:
      return TokenKind::T_STAR;
    case TokenKind::T_SLASH_EQUAL:
      return TokenKind::T_SLASH;
    case TokenKind::T_PERCENT_EQUAL:
      return TokenKind::T_PERCENT;
    case TokenKind::T_PLUS_EQUAL:
      return TokenKind::T_PLUS;
    case TokenKind::T_MINUS_EQUAL:
      return TokenKind::T_MINUS;
    case TokenKind::T_LESS_LESS_EQUAL:
      return TokenKind::T_LESS_LESS;
    case TokenKind::T_AMP_EQUAL:
      return TokenKind::T_AMP;
    case TokenKind::T_CARET_EQUAL:
      return TokenKind::T_CARET;
    case TokenKind::T_BAR_EQUAL:
      return TokenKind::T_BAR;
    case TokenKind::T_GREATER_GREATER_EQUAL:
      return TokenKind::T_GREATER_GREATER;
    default:
      return op;
  }  // switch
}

}  // namespace cxx
