/* SPDX-License-Identifier: Apache-2.0 */
#include "controller.h"
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace sp_maintenance {

namespace fs = std::filesystem;

static const char *journal_header = "SPEARKA-JOURNAL/1";
static const char *authorization_header = "SPEARKA-AUTHORIZATION/1";
static const char *deployed_header = "SPEARKA-DEPLOYED/1";
static const char *automatic_header = "SPEARKA-AUTOMATIC/1";

/**
 * @brief Replaces a file as a whole, and returns once it would survive a power cut.
 *
 * @param path  The file.
 * @param text  Its content.
 * @return true on success.
 */

static bool write_file(const std::string &path, const std::string &text)
{
    const std::string fresh = path + ".new";
    int fd = open(fresh.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0)
        return false;
    size_t done = 0;
    while (done < text.size()) {
        ssize_t n = write(fd, text.data() + done, text.size() - done);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            break;
        done += static_cast<size_t>(n);
    }
    bool ok = done == text.size() && fsync(fd) == 0;
    ok = close(fd) == 0 && ok;
    if (!ok || rename(fresh.c_str(), path.c_str()) != 0)
        return false;
    int dir = open(fs::path(path).parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0)
        return false;
    ok = fsync(dir) == 0;
    close(dir);
    return ok;
}

/**
 * @brief Reads a file, believed only when it is a private regular file of this user.
 *
 * @param path  The file.
 * @param text  Receives its content.
 * @return true on success.
 */

static bool read_file(const std::string &path, std::string &text)
{
    int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0)
        return false;
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
        !(st.st_mode & 077) && st.st_nlink == 1 && st.st_size <= 65536;
    text.clear();
    char buffer[4096];
    while (ok) {
        ssize_t n = read(fd, buffer, sizeof(buffer));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 || text.size() > 65536)
            ok = false;
        if (n <= 0)
            break;
        text.append(buffer, static_cast<size_t>(n));
    }
    close(fd);
    return ok;
}

/**
 * @brief Writes a plan as the lines both files share.
 *
 * @param p         The plan.
 * @param previous  The commit that is deployed.
 * @return The lines.
 */

static std::string plan_fields(const Plan &p, const std::string &previous)
{
    return "parent=" + p.parent + "\ncandidate=" + p.candidate + "\nbranch=" + p.branch +
        "\nimage=" + p.image + "\ncontainer=" + p.container +
        "\ncommit=" + p.request.commit + "\ninclude_data=" +
        (p.request.include_data ? "1" : "0") + "\nrename=" +
        (p.rename ? "1" : "0") + "\nprevious=" + previous + "\n";
}

/**
 * @brief Reads the "name=value" lines of a file.
 *
 * @param text    The whole file.
 * @param header  The first line it must have.
 * @param fields  Receives the values by name.
 * @return true when every line is well formed and no name comes twice.
 */

static bool parse_fields(const std::string &text, const std::string &header,
                         std::map<std::string, std::string> &fields)
{
    std::istringstream lines(text);
    std::string line;
    if (!std::getline(lines, line) || line != header)
        return false;
    while (std::getline(lines, line)) {
        auto equal = line.find('=');
        if (equal == std::string::npos ||
            !fields.emplace(line.substr(0, equal), line.substr(equal + 1)).second)
            return false;
    }
    return true;
}

/**
 * @brief Writes the journal in the working directory of its plan.
 *
 * @param j  The journal.
 * @return true on success.
 */

bool save_journal(const Journal &j)
{
    return write_file(j.plan.work + "/journal", std::string(journal_header) + "\n" +
        plan_fields(j.plan, j.previous) + "state=" + j.state + "\nstep=" + j.step + "\n");
}

/**
 * @brief Reads the journal of a working directory.
 *
 * @param work  The directory.
 * @param j     Receives the journal.
 * @return true when there is a valid one.
 */

bool load_journal(const std::string &work, Journal &j)
{
    std::string text;
    std::map<std::string, std::string> f;
    if (!read_file(work + "/journal", text) || !parse_fields(text, journal_header, f) ||
        f.size() != 11)
        return false;
    j.plan.parent = f["parent"];
    j.plan.candidate = f["candidate"];
    j.plan.branch = f["branch"];
    j.plan.deployed = f["previous"];
    j.plan.image = f["image"];
    j.plan.container = f["container"];
    j.plan.request.commit = f["commit"];
    j.plan.request.include_data = f["include_data"] == "1";
    j.plan.rename = f["rename"] == "1";
    j.plan.work = work;
    j.previous = f["previous"];
    j.state = f["state"];
    j.step = f["step"];
    return validate_plan(j.plan) && valid_commit(j.previous) && !j.state.empty() &&
        !j.step.empty();
}

/**
 * @brief Remembers the commit that was deployed.
 *
 * @param p  The plan that was applied.
 * @return true on success.
 */

bool save_deployed(const Plan &p)
{
    return write_file((fs::path(p.work).parent_path() / "deployed").string(),
        std::string(deployed_header) + "\nparent=" + p.parent + "\ncommit=" +
        p.request.commit + "\n");
}

/**
 * @brief Gives the commit that is deployed.
 *
 * @param p  A plan for the same directory.
 * @return The commit; "" when none was recorded.
 */

std::string load_deployed(const Plan &p)
{
    std::string text;
    std::map<std::string, std::string> f;
    if (!read_file((fs::path(p.work).parent_path() / "deployed").string(), text) ||
        !parse_fields(text, deployed_header, f) || f["parent"] != p.parent ||
        !valid_commit(f["commit"]))
        return "";
    return f["commit"];
}

/**
 * @brief Allows, or no longer allows, every commit of a branch to be deployed.
 *
 * @param p   Its parent and branch, with a working directory.
 * @param on  Whether it is allowed.
 * @return true on success.
 */

bool save_automatic(const Plan &p, bool on)
{
    const std::string path = (fs::path(p.work).parent_path() / "automatic").string();
    if (on)
        return write_file(path, std::string(automatic_header) + "\nparent=" + p.parent +
            "\nbranch=" + p.branch + "\n");
    std::error_code ec;
    fs::remove(path, ec);
    return !ec;
}

/**
 * @brief Tells whether every commit of a branch may be deployed.
 *
 * @param p  Its parent and branch, with a working directory.
 * @return true when the operator allowed it.
 */

bool load_automatic(const Plan &p)
{
    std::string text;
    std::map<std::string, std::string> f;
    return read_file((fs::path(p.work).parent_path() / "automatic").string(), text) &&
        parse_fields(text, automatic_header, f) && f.size() == 2 &&
        f["parent"] == p.parent && f["branch"] == p.branch;
}

/**
 * @brief Allows one plan to be applied once without a question.
 *
 * @param p         The plan.
 * @param previous  The commit that is deployed.
 * @param expires   When it ends, in seconds since the epoch.
 * @return true on success.
 */

bool save_authorization(const Plan &p, const std::string &previous, long long expires)
{
    return write_file(p.work + "/authorization", std::string(authorization_header) + "\n" +
        plan_fields(p, previous) + "expires=" + std::to_string(expires) + "\n");
}

/**
 * @brief Uses up the authorization of a plan.
 *
 * @param p         The plan.
 * @param previous  The commit that is deployed.
 * @param now       The time, in seconds since the epoch.
 * @param why       Receives the reason of a refusal.
 * @return true when it covers this plan; it is then spent.
 */

bool take_authorization(const Plan &p, const std::string &previous, long long now,
                        std::string &why)
{
    const std::string path = p.work + "/authorization";
    std::string text;
    if (!read_file(path, text)) {
        why = "no usable authorization for this commit: run authorize first";
        return false;
    }
    const std::string expected = std::string(authorization_header) + "\n" +
        plan_fields(p, previous) + "expires=";
    if (!text.starts_with(expected)) {
        why = "the authorization is for another plan, or the version deployed has changed since";
        return false;
    }
    std::istringstream rest(text.substr(expected.size()));
    long long expires = 0;
    if (!(rest >> expires) || now >= expires) {
        why = "the authorization has expired";
        return false;
    }

    // Spent before anything is done with it: it never serves twice.

    if (rename(path.c_str(), (path + ".used").c_str()) != 0) {
        why = "the authorization cannot be marked as used";
        return false;
    }
    return true;
}

}
