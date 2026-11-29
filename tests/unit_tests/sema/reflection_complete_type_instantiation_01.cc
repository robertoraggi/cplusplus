// RUN: %cxx -std=c++26 -fsyntax-only %s

#include <meta>

using namespace std::meta;

template <class T>
struct Holder {
  T value;
  char tag;
};

template <class T>
struct OnlyDeclared;

static_assert(is_complete_type(^^Holder<int>));
static_assert(size_of(^^Holder<long>) == sizeof(Holder<long>));
static_assert(alignment_of(^^Holder<double>) == alignof(Holder<double>));
static_assert(nonstatic_data_members_of(^^Holder<short>,
                                        access_context::unchecked())
                  .size() == 2);
static_assert(type_of(nonstatic_data_members_of(
                  ^^Holder<float>, access_context::unchecked())[0]) ==
              ^^float);
static_assert(!is_complete_type(^^OnlyDeclared<int>));

consteval bool completeFromEvaluation() {
  return is_complete_type(^^Holder<unsigned>) &&
         size_of(^^Holder<unsigned>) == sizeof(Holder<unsigned>);
}
static_assert(completeFromEvaluation());
