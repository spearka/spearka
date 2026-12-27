/* SPDX-License-Identifier: Apache-2.0 */
#include "controller.h"
#include <cstdio>
#include <filesystem>
#include <sstream>

namespace sp_maintenance {

namespace fs = std::filesystem;

static const char *git = "/usr/bin/git";
static const char *docker = "/usr/bin/docker";
static const char *cmake = "/usr/bin/cmake";
static const char *ctest = "/usr/bin/ctest";
static const char *python = "/usr/bin/python3";

static bool path_ok(const std::string &s)
{
    if (s.empty() || s[0] != '/' || s == "/" || s.size() > 4096)
        return false;
    for (unsigned char c : s)
        if (c <= 32 || c == 127 || c == '|')
            return false;
    return fs::path(s).lexically_normal().string() == s && s.back() != '/';
}

bool validate_plan(const Plan &p)
{
    return path_ok(p.parent) && path_ok(p.candidate) &&
        fs::path(p.candidate).parent_path() == fs::path(p.parent) &&
        p.candidate != p.parent + "/spear" && p.candidate != p.parent + "/spearka" &&
        valid_commit(p.request.commit) &&
        (p.container.empty() || (p.container.size() == 64 && valid_commit(p.container)));
}

static bool git_clean(Runner &r, const std::string &path, std::string &head)
{
    std::string status, top;
    return r.run({git, "-C", path, "rev-parse", "--show-toplevel"}, &top) &&
        top == path + "\n" &&
        r.run({git, "-C", path, "rev-parse", "HEAD"}, &head) &&
        !head.empty() && head.back() == '\n' &&
        (head.pop_back(), valid_commit(head)) &&
        r.run({git, "--no-optional-locks", "-C", path, "status", "--porcelain=v1",
               "--untracked-files=all"}, &status) && status.empty();
}

static bool overlap(const fs::path &a, const fs::path &b)
{
    auto i = a.begin();
    auto j = b.begin();
    while (i != a.end() && j != b.end()) {
        if (*i != *j)
            return false;
        ++i;
        ++j;
    }
    return true;
}

static bool check_containers(const Plan &p, Runner &r, std::string *source_dest = nullptr)
{
    std::string contents;
    if (!r.run({docker, "ps", "--no-trunc", "-q"}, &contents))
        return false;
    bool selected = false;
    std::istringstream list(contents);
    for (std::string id; std::getline(list, id);) {
        if (id.size() != 64 || !valid_commit(id))
            return false;
        std::string mounts;
        if (!r.run({docker, "inspect", "--type", "container", "--format",
            "{{.Id}}\n{{.State.Running}}\n{{index .Config.Labels \"spearka.editor\"}}\n{{index .Config.Labels \"spear.editor\"}}\n{{range .Mounts}}{{printf \"%s|%s\\n\" .Source .Destination}}{{end}}",
            id}, &mounts))
            return false;
        std::istringstream lines(mounts);
        std::string actual, running, label, old_label;
        if (!std::getline(lines, actual) || !std::getline(lines, running) ||
            actual != id || running != "true" || !std::getline(lines, label) ||
            !std::getline(lines, old_label))
            return false;
        bool affected = false, source = false, state = false;
        std::string destination;
        for (std::string line; std::getline(lines, line);) {
            if (line.empty())
                continue;
            auto sep = line.find('|');
            if (sep == std::string::npos || line.find('|', sep + 1) != std::string::npos)
                return false;
            std::string src = line.substr(0, sep), dst = line.substr(sep + 1);
            if (src.empty() || src[0] != '/' || dst.empty() || dst[0] != '/')
                return false;
            // Canonicalize existing paths, including former-name aliases.
            std::error_code ec;
            fs::path canonical = fs::weakly_canonical(src, ec);
            if (ec)
                return false;
            const std::vector<std::string> suffixes = p.request.include_data ?
                std::vector<std::string>{"", "-private", "-state", "-images"} :
                std::vector<std::string>{"", "-private"};
            for (const auto &suffix : suffixes)
                for (const auto &name : {"spear", "spearka"})
                    if (overlap(canonical, fs::path(p.parent) / (name + suffix)))
                        affected = true;
            if (canonical == fs::path(p.parent) / "spear" &&
                (dst == "/opt/llm/spear" || dst == "/opt/llm/spearka")) {
                source = true;
                destination = dst;
            }
            if (dst == "/state")
                state = true;
        }
        if (id == p.container) {
            if (!source || !state || (label != p.parent && old_label != p.parent))
                return false;
            selected = true;
            if (source_dest)
                *source_dest = destination;
        } else if (affected || label == p.parent || old_label == p.parent) {
            std::fprintf(stderr, "Another running container overlaps the migration paths: %s\n", id.c_str());
            return false;
        }
    }
    return p.container.empty() || selected;
}

bool preflight(const Plan &p, Runner &r, std::string &previous)
{
    if (!validate_plan(p))
        return false;
    const std::string old = p.parent + "/spear", now = p.parent + "/spearka";
    std::error_code ec;
    if (fs::exists(fs::symlink_status(now, ec)) ||
        (ec && ec != std::errc::no_such_file_or_directory))
        return false;
    ec.clear();
    if (fs::canonical(old, ec) != old || ec)
        return false;
    if (fs::canonical(p.candidate, ec) != p.candidate || ec)
        return false;
    std::string head, branch;
    return git_clean(r, old, previous) &&
        r.run({git, "-C", old, "symbolic-ref", "--short", "HEAD"}, &branch) &&
        branch == "main\n" &&
        git_clean(r, p.candidate, head) && head == p.request.commit &&
        r.run({git, "-C", old, "merge-base", "--is-ancestor", previous, head}) &&
        check_containers(p, r);
}

static bool build(const Plan &p, Runner &r, const std::string &checkout)
{
    const std::string dir = checkout + "/build-maintenance-" + p.request.commit.substr(0, 12);
    std::error_code ec;
    if (!fs::create_directory(dir, ec) || ec) {
        std::fprintf(stderr, "Build directory already exists or cannot be created: %s\n", dir.c_str());
        return false;
    }
    return r.run({cmake, "-S", checkout, "-B", dir,
                  "-DSPEARKA_WERROR=ON", "-DSPEARKA_BUILD_SNR=OFF", "-DSPEARKA_BUILD_TESTS=ON",
                  "-DSPEARKA_BIN_DIR=" + dir + "/bin"}) &&
        r.run({cmake, "--build", dir, "-j", "4"}) &&
        r.run({ctest, "--test-dir", dir, "--output-on-failure", "--no-tests=error", "-R",
               "maintenance|checkout_migration|ssh"});
}

bool execute(const Plan &p, Runner &r, const std::string &previous, std::string &stage)
{
    std::string head;
    stage = "revalidate";
    if (!preflight(p, r, head) || head != previous)
        return false;
    std::vector<std::string> rename{python, p.candidate + "/scripts/rename-checkouts.py",
                                   "--parent", p.parent};
    if (p.request.include_data)
        rename.push_back("--include-data");
    stage = "migration plan";
    if (!r.run(rename))
        return false;
    stage = "prebuild and tests";
    if (!build(p, r, p.candidate))
        return false;
    stage = "revalidate before stop";
    if (!preflight(p, r, head) || head != previous)
        return false;
    if (!p.container.empty()) {
        stage = "stop bridge and tunnel";
        std::string mount;
        if (!check_containers(p, r, &mount) ||
            !r.run({docker, "exec", p.container, mount + "/docker/spearka-connect", "stop"}))
            return false;
        stage = "stop selected container";
        if (!r.run({docker, "stop", "-t", "30", p.container}))
            return false;
    }
    stage = "verify offline mounts";
    Plan offline = p;
    offline.container.clear();
    if (!check_containers(offline, r))
        return false;
    stage = "rename checkouts";
    rename.push_back("--apply");
    rename.push_back("--offline");
    if (!r.run(rename))
        return false;
    const std::string checkout = p.parent + "/spearka";
    stage = "fast-forward main";
    if (!git_clean(r, checkout, head) || head != previous ||
        !r.run({git, "-C", checkout, "merge", "--ff-only", p.request.commit}) ||
        !git_clean(r, checkout, head) || head != p.request.commit)
        return false;
    stage = "build canonical checkout";
    if (!build(p, r, checkout))
        return false;
    // Keep previous binaries and publish only after the staged build/tests.
    stage = "publish binaries";
    const fs::path bin = fs::path(checkout) / "bin";
    const fs::path backup = fs::path(checkout) / ("build-maintenance-previous-" + previous.substr(0, 12));
    const fs::path built = fs::path(checkout) /
        ("build-maintenance-" + p.request.commit.substr(0, 12)) / "bin";
    std::error_code ec;
    if (!fs::is_directory(built, ec) || ec || fs::is_symlink(built, ec))
        return false;
    ec.clear();
    if (fs::exists(fs::symlink_status(backup, ec)) ||
        (ec && ec != std::errc::no_such_file_or_directory))
        return false;
    ec.clear();
    bool had_bin = fs::exists(fs::symlink_status(bin, ec));
    if (ec && ec != std::errc::no_such_file_or_directory)
        return false;
    if (had_bin) {
        if (!fs::is_directory(bin, ec) || ec || fs::is_symlink(bin, ec))
            return false;
        fs::rename(bin, backup, ec);
        if (ec)
            return false;
    }
    fs::rename(built, bin, ec);
    if (ec) {
        if (had_bin) {
            std::error_code rollback;
            fs::rename(backup, bin, rollback);
            if (rollback)
                std::fprintf(stderr, "Binary backup remains at %s\n", backup.c_str());
        }
        return false;
    }
    stage = "start bridge and tunnel";
    if (!r.run({checkout + "/scripts/docker/spearka", "--attach", "spearka-connect", "start"}))
        return false;
    stage = "verify bridge and tunnel status";
    if (!r.run({checkout + "/scripts/docker/spearka", "--attach", "spearka-connect", "status"}))
        return false;
    stage = "complete";
    return true;
}

}
