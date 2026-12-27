/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */

#include <client/maintenance/inbox.h>

#include <cerrno>
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace sp_maintenance {

namespace {

constexpr size_t max_proposal_bytes = 256;
constexpr size_t max_config_bytes = 4096;

/**
 * @brief Opens each directory component without following any symlink.
 *
 * @param path The absolute inbox path.
 * @return An owned descriptor of the pre-existing private directory, or -1.
 */

int open_inbox(const std::string &path)
{
	if (!inbox_error(path).empty())
		return -1;

	int fd = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	size_t start = 1;
	while (fd >= 0 && start < path.size()) {
		const size_t end = path.find('/', start);
		const std::string part = path.substr(start, end - start);
		const int next = openat(fd, part.c_str(),
				       O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
		close(fd);
		fd = next;
		if (end == std::string::npos)
			break;
		start = end + 1;
	}

	struct stat st{};
	if (fd >= 0 && (fstat(fd, &st) != 0 || st.st_uid != getuid() ||
	    (st.st_mode & 077))) {
		close(fd);
		return -1;
	}

	return fd;
}

/**
 * @brief Reads only a private single-link regular file within a strict bound.
 *
 * @param fd The open file.
 * @param limit The maximum number of bytes.
 * @param text Receives the bytes.
 * @return True on success.
 */

bool read_private(int fd, size_t limit, std::string &text)
{
	struct stat before{}, after{};
	if (fstat(fd, &before) != 0 || !S_ISREG(before.st_mode) ||
	    before.st_uid != getuid() || (before.st_mode & 077) ||
	    before.st_nlink != 1 || before.st_size < 0 ||
	    static_cast<size_t>(before.st_size) > limit)
		return false;

	text.clear();
	char buffer[256];
	for (;;) {
		const ssize_t n = read(fd, buffer, sizeof(buffer));
		if (n < 0 && errno == EINTR)
			continue;
		if (n < 0 || static_cast<size_t>(n) > limit - text.size())
			return false;
		if (n == 0)
			break;
		text.append(buffer, static_cast<size_t>(n));
	}

	return fstat(fd, &after) == 0 && after.st_nlink == 1 &&
	       before.st_size == after.st_size &&
	       text.size() == static_cast<size_t>(after.st_size) &&
	       before.st_mtim.tv_sec == after.st_mtim.tv_sec &&
	       before.st_mtim.tv_nsec == after.st_mtim.tv_nsec &&
	       before.st_ctim.tv_sec == after.st_ctim.tv_sec &&
	       before.st_ctim.tv_nsec == after.st_ctim.tv_nsec;
}

/**
 * @brief Renames within the inbox without replacing an existing entry.
 *
 * @param fd The directory descriptor.
 * @param from The fixed source name.
 * @param to The fixed destination name.
 * @return Zero on success; -1 on refusal (including unsupported kernels).
 */

int rename_exclusive(int fd, const char *from, const char *to)
{
	return static_cast<int>(syscall(SYS_renameat2, fd, from, fd, to,
					RENAME_NOREPLACE));
}

} // namespace

std::string inbox_error(const std::string &path)
{
	if (path.size() < 2 || path.size() >= max_config_bytes || path.front() != '/' ||
	    path.back() == '/' || path.find("//") != std::string::npos)
		return "not a canonical absolute path";

	for (const unsigned char c : path)
		if (c < 32 || c == 127)
			return "a path with control characters";

	size_t start = 1;
	while (start < path.size()) {
		const size_t end = path.find('/', start);
		const std::string part = path.substr(start, end - start);
		if (part == "." || part == "..")
			return "a path with a dot segment";
		if (end == std::string::npos)
			break;
		start = end + 1;
	}

	return "";
}

std::string load_inbox_config(const std::string &path, InboxConfig &config, std::string &why)
{
	config.inbox.clear();
	why.clear();
	const int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
	if (fd < 0) {
		why = "the inbox configuration cannot be read";
		return why;
	}

	std::string text;
	const bool ok = read_private(fd, max_config_bytes, text);
	close(fd);
	if (!ok || !text.ends_with("\n")) {
		why = "the inbox configuration is not one private line";
		return why;
	}

	text.pop_back();
	why = inbox_error(text);
	if (!why.empty())
		return why;

	config.inbox = text;
	return "";
}

std::string submit_proposal(const std::string &inbox, const std::string &text)
{
	if (text.empty() || text.size() > max_proposal_bytes || text.back() != '\n')
		return "the proposal is not one complete proposal";

	const int dir = open_inbox(inbox);
	if (dir < 0)
		return "the inbox is not a pre-existing private directory";

	const char *stage = ".proposal.tmp";
	const int fd = openat(dir, stage, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW |
			      O_CLOEXEC, 0600);
	if (fd < 0) {
		close(dir);
		return "the proposal staging file cannot be created exclusively";
	}

	size_t written = 0;
	while (written < text.size()) {
		const ssize_t n = write(fd, text.data() + written, text.size() - written);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			break;
		written += static_cast<size_t>(n);
	}

	bool ok = written == text.size() && fsync(fd) == 0;
	if (close(fd) != 0)
		ok = false;
	if (ok)
		ok = rename_exclusive(dir, stage, "proposal") == 0;
	if (!ok)
		unlinkat(dir, stage, 0);

	close(dir);
	return ok ? "" : "the proposal could not be published exclusively";
}

InboxStatus take_inbox_proposal(const InboxConfig &config, const std::string &head,
				Proposal &proposal, std::string &why)
{
	why.clear();
	proposal = Proposal{};
	const int dir = open_inbox(config.inbox);
	if (dir < 0) {
		why = "no pre-existing private inbox is configured";
		return InboxStatus::refused;
	}

	const char *claimed = ".proposal.claimed";
	if (rename_exclusive(dir, "proposal", claimed) != 0) {
		const int error = errno;
		close(dir);
		if (error == ENOENT)
			return InboxStatus::empty;
		why = "the proposal cannot be claimed exclusively";
		return InboxStatus::refused;
	}

	std::string text;
	const int fd = openat(dir, claimed, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
	const bool ok = fd >= 0 && read_private(fd, max_proposal_bytes, text);
	if (fd >= 0)
		close(fd);
	const bool removed = unlinkat(dir, claimed, 0) == 0;
	close(dir);

	Proposal candidate;
	if (!ok || !removed)
		why = "the claimed proposal is not a removable private regular file";
	else if (!parse_proposal(text, candidate))
		why = "the proposal is not one proposal of a closed operation";
	else if (candidate.commit != head)
		why = "the proposal does not name the head of the branch";

	if (!why.empty())
		return InboxStatus::refused;

	proposal = candidate;
	return InboxStatus::received;
}

} // namespace sp_maintenance
