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

#include <cxx/private/path.h>

#include <system_error>

namespace cxx::fs {

auto working_directory() -> path {
  if constexpr (!kHasProcessWorkingDirectory) return path{"/"};

  std::error_code ec;
  auto directory = std::filesystem::current_path(ec);
  if (ec || directory.empty()) return path{"/"};
  return directory;
}

namespace {

[[nodiscard]] auto weaklyCanonical(const path& file) -> path {
  std::error_code ec;
  auto canonical = std::filesystem::weakly_canonical(file, ec);
  if (ec) return file;
  return canonical;
}

}  // namespace

auto file_identity(const path& file) -> path {
  FileIdentities identities;
  return path{identities.of(file.string())};
}

auto FileIdentities::of(const std::string& fileName) -> const std::string& {
  if (auto it = files_.find(fileName); it != files_.end()) return it->second;
  auto identity = resolve(path{fileName}).string();
  return files_.emplace(fileName, std::move(identity)).first->second;
}

auto FileIdentities::resolve(const path& file) -> path {
  const auto absolute = file.is_absolute() ? file : working_directory() / file;
  if constexpr (!kHasProcessWorkingDirectory)
    return absolute.lexically_normal();

  const auto name = absolute.filename();
  if (name.empty() || name == "." || name == "..") {
    return weaklyCanonical(absolute);
  }

  auto candidate = canonicalDirectory(absolute.parent_path()) / name;
  std::error_code ec;
  if (std::filesystem::is_symlink(candidate, ec)) {
    return weaklyCanonical(candidate);
  }
  return candidate;
}

auto FileIdentities::canonicalDirectory(const path& directory) -> const path& {
  auto key = directory.string();
  if (auto it = directories_.find(key); it != directories_.end())
    return it->second;
  auto parent = directory.parent_path();
  auto name = directory.filename();
  path canonical;
  if (name.empty() || name == "." || name == ".." || parent == directory) {
    canonical = weaklyCanonical(directory);
  } else {
    auto candidate = canonicalDirectory(parent) / name;
    std::error_code ec;
    if (!std::filesystem::is_symlink(candidate, ec)) {
      canonical = std::move(candidate);
    } else {
      canonical = weaklyCanonical(candidate);
    }
  }
  return directories_.emplace(std::move(key), std::move(canonical))
      .first->second;
}

}  // namespace cxx::fs
