/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */

#include <client/maintenance/inbox.h>

#include <client/maintenance/propose.h>

#include <cerrno>
#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

namespace sp_maintenance {

namespace {

// What the proposal file must be: regular, one link only, owned by this user,
// private, and bounded in size. Anything else is not a proposal.

constexpr off_t kMaxProposalBytes = 65536;

constexpr mode_t kPrivateMode = 0600;

constexpr mode_t kInboxDirMode = 0700;

/**
 * @brief Checks that a directory is one of this user's, private and not a link.
 *
 * @param path  The directory.
 * @return true when it is.
 */

bool dir_ok(const std::string &path)
{
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != getuid() ||
        st.st_mode & 077)
        return false;
    return true;
}

/**
 * @brief Reads a proposal file, believed only when it is a private regular file.
 *
 * @param fd    The open file.
 * @param text  Receives its content.
 * @return true on success.
 */

bool read_all(int fd, std::string &text)
{
    text.clear();
    char buffer[4096];
    for (;;) {
        ssize_t n = read(fd, buffer, sizeof(buffer));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 || text.size() > static_cast<size_t>(kMaxProposalBytes))
            return false;
        if (n == 0)
            break;
        text.append(buffer, static_cast<size_t>(n));
    }
    return true;
}

} // namespace

std::string inbox_error(const std::string &value)
{
    if (value.empty() || value.front() != '/' || value.find("//") != std::string::npos)
        return "not an absolute path";
    if (value.find('\n') != std::string::npos)
        return "a path with a line break";
    std::string rest = value;
    while (rest.find('/') != std::string::npos) {
        const std::size_t end = rest.find('/');
        const std::string part = rest.substr(0, end == std::string::npos ? rest.size() : end);
        if (part == "." || part == "..")
            return "a path with a dot segment";
        rest = end == std::string::npos ? "" : rest.substr(end + 1);
    }
    return "";
}

bool inbox_path_ok(const std::string &path)
{
    return inbox_error(path).empty() && path.size() < kMaxProposalBytes;
}

std::string load_inbox_config(const std::string &path, InboxConfig &config, std::string &why)
{
    // The configuration is read by the same rules as the host's other state
    // files: private, regular, single link, one line.

    int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        why = "the inbox configuration cannot be read";
        return why;
    }
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
        !(st.st_mode & 077) && st.st_nlink == 1 && st.st_size <= kMaxProposalBytes;
    if (!ok) {
        why = "the inbox configuration is not a private regular file";
        close(fd);
        return why;
    }
    std::string text;
    ok = read_all(fd, text);
    close(fd);
    if (!ok || !text.ends_with("\n")) {
        why = "the inbox configuration is not one line";
        return why;
    }
    text.pop_back();
    if (text.find('\n') != std::string::npos) {
        why = "the inbox configuration is not one line";
        return why;
    }
    const std::string error = inbox_error(text);
    if (!error.empty()) {
        why = "the inbox names " + error;
        return why;
    }
    config.inbox = text;
    return "";
}

std::string submit_proposal(const std::string &inbox, const std::string &text)
{
    // The chat side writes only where the operator configured. It never reads
    // the host state, and it never writes into it.

    const std::string error = inbox_error(inbox);
    if (!error.empty())
        return "the inbox " + error;
    if (text.empty() || text.size() > kMaxProposalBytes || text.back() != '\n')
        return "the proposal is not one complete proposal";

    struct stat st{};
    if (stat(inbox.c_str(), &st) != 0) {
        if (errno != ENOENT)
            return "the inbox cannot be reached";
        if (mkdir(inbox.c_str(), kInboxDirMode) != 0)
            return "the inbox directory cannot be created";
        if (stat(inbox.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
            return "the inbox is not a directory";
        if (st.st_uid != getuid() || st.st_mode & 077)
            return "the inbox is not one of this user's";
    } else if (!S_ISDIR(st.st_mode) || st.st_uid != getuid() || st.st_mode & 077) {
        return "the inbox is not a private directory of this user";
    }

    // The file is created exclusively (O_CREAT|O_EXCL), private from the start,
    // single link: a second submission for the same pending proposal is a
    // refusal, not a replacement. The bytes are written with write(2) on the
    // descriptor, so a failure is the descriptor's own error, not a stdio one.

    const std::string path = inbox + "/proposal";
    const int fd =
        open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, kPrivateMode);
    if (fd < 0)
        return errno == EEXIST ? "a proposal is already pending in the inbox"
                               : "the proposal cannot be written";
    size_t written = 0;
    bool ok = true;
    while (ok && written < text.size()) {
        const ssize_t n = write(fd, text.data() + written, text.size() - written);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0) {
            ok = false;
            break;
        }
        written += static_cast<size_t>(n);
    }
    const bool flushed = ok && written == text.size() && fsync(fd) == 0 && close(fd) == 0;
    if (!flushed) {
        if (written < text.size())
            unlink(path.c_str());
        return "the proposal could not be written whole";
    }
    return "";
}

std::string take_inbox_proposal(const InboxConfig &config, const std::string &head,
    std::string &why)
{
    // The host side reads only the directory the operator configured, never a
    // path named by a proposal. What it reads is not trusted: a malformed
    // proposal, a link, a hard link, a foreign file and a proposal for another
    // commit are all refused, and a refusal is reported, never acted on.

    why.clear();
    const std::string inbox = config.inbox;
    if (!inbox_path_ok(inbox)) {
        why = "no inbox: the operator has not configured a private one";
        return why;
    }
    if (!dir_ok(inbox)) {
        why = "the inbox is not a private directory of this user";
        return why;
    }

    const std::string path = inbox + "/proposal";
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) {
        if (errno != ENOENT)
            why = "the proposal cannot be read";
        return why;
    }
    if (!S_ISREG(st.st_mode) || st.st_uid != getuid() || st.st_nlink != 1 ||
        st.st_mode & 077 || st.st_size > kMaxProposalBytes) {
        why = "the proposal is not a private regular file";
        return why;
    }

    // The proposal is claimed by renaming it aside: one read per proposal,
    // even when several readers come, and the file is never read while a
    // submission could still be in flight through it.

    const std::string claimed = path + ".claimed";
    if (rename(path.c_str(), claimed.c_str()) != 0) {
        why = errno == ENOENT ? "" : "the proposal cannot be claimed";
        return why;
    }

    std::string text;
    struct stat claimed_st{};
    int fd = open(claimed.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0 || fstat(fd, &claimed_st) != 0 || !S_ISREG(claimed_st.st_mode) ||
        claimed_st.st_uid != getuid() || claimed_st.st_nlink != 1 ||
        claimed_st.st_mode & 077 || claimed_st.st_size > kMaxProposalBytes ||
        !read_all(fd, text)) {
        if (fd >= 0)
            close(fd);
        unlink(claimed.c_str());
        why = "the proposal is not a private regular file";
        return why;
    }
    close(fd);

    // The file is discarded whatever it says: no refused proposal stays in the
    // inbox to be read again, and no accepted one stays to be answered twice.

    Proposal proposal;
    std::string verdict;
    if (!parse_proposal(text, proposal)) {
        verdict = "the proposal is not one proposal of a closed operation";
    } else if (proposal.commit != head) {
        verdict = "the proposal does not name the head of the branch";
    } else {
        verdict = "taken";
    }

    if (verdict == "taken") {
        const std::string handled = path + ".handled";
        if (rename(claimed.c_str(), handled.c_str()) != 0) {
            why = "the proposal was taken but cannot be archived";
            return why;
        }
        return "";
    }

    unlink(claimed.c_str());
    why = verdict;
    return why;
}

} // namespace sp_maintenance
