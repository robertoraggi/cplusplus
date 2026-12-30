// RUN: %cxx --target=arm64-apple-macosx -E %s | %filecheck %s --check-prefix=CXX
// RUN: %cxx --target=x86_64-linux-gnu -E %s | %filecheck %s --check-prefix=CXX
// RUN: %cxx --target=arm64-apple-macosx -fno-exceptions -fno-rtti -E %s | %filecheck %s --check-prefix=NOEH
// RUN: %cxx --target=arm64-apple-macosx -xc -E %s | %filecheck %s --check-prefix=C

// CXX: exceptions = 1 1
// NOEH: exceptions = 0 0
// C: exceptions = 0 0
exceptions = __has_feature(cxx_exceptions) __has_extension(cxx_exceptions)

// CXX: rtti = 1 1
// NOEH: rtti = 0 0
// C: rtti = 0 0
rtti = __has_feature(cxx_rtti) __has_extension(cxx_rtti)

// CXX: cxx_features = 1 1 1 1 1 1
// NOEH: cxx_features = 1 1 1 1 1 1
// C: cxx_features = 0 0 0 0 0 0
cxx_features = __has_feature(cxx_rvalue_references) __has_extension(cxx_nullptr) __has_extension(cxx_variadic_templates) __has_feature(__cxx_nullptr__) __has_extension(cxx_strong_enums) __has_feature(cxx_nonstatic_member_init)

// CXX: c_features = 0 1 0 1
// C: c_features = 1 1 0 1
c_features = __has_feature(c_static_assert) __has_extension(c_static_assert) __has_feature(c_attributes) __has_extension(c_attributes)

// CXX: fixed_enum = 0 1
// C: fixed_enum = 0 1
fixed_enum = __has_feature(cxx_fixed_enum) __has_extension(cxx_fixed_enum)

// CXX: unknown = 0 0
// C: unknown = 0 0
unknown = __has_feature(not_a_feature) __has_extension(__not_a_feature__)

// CXX: deprecated_attribute = 1 1
// C: deprecated_attribute = 1 1
deprecated_attribute = __has_feature(attribute_deprecated_with_message) __has_feature(attribute_deprecated_with_replacement)
