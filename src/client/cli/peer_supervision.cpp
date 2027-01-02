/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/** Local, bounded, non-blocking chat supervision. No daemon or terminal injection. */

#include <client/cli/peer_supervision.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr size_t max_payload = 4096;

bool address(const std::string &path, sockaddr_un *addr)
{
	if (path.size() >= sizeof(addr->sun_path))
		return false;

	addr->sun_family = AF_UNIX;
	memcpy(addr->sun_path, path.c_str(), path.size() + 1);
	return true;
}

int channel()
{
	return socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
}

bool same_user(int fd)
{
	struct ucred cred = {};
	socklen_t size = sizeof(cred);

	return getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &size) == 0 &&
	       size == sizeof(cred) && cred.uid == geteuid();
}

bool identifier(const std::string &s)
{
	return s.size() == 16 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

bool readable(int fd)
{
	pollfd event = { fd, POLLIN, 0 };

	return fd >= 0 && poll(&event, 1, 0) > 0;
}
} // namespace

PeerSupervision::~PeerSupervision()
{
	detach();
	if (listener >= 0) {
		close(listener);
		unlink(path.c_str());
	}
}

bool PeerSupervision::open(const char *state)
{
	unsigned long long nonce;
	char name[17];
	struct stat st;
	sockaddr_un addr = {};

	directory = std::string(state) + "/live-chat-" + std::to_string(geteuid());
	if ((mkdir(directory.c_str(), 0700) && errno != EEXIST) ||
	    lstat(directory.c_str(), &st) || !S_ISDIR(st.st_mode) ||
	    st.st_uid != geteuid() || (st.st_mode & 0077) ||
	    getrandom(&nonce, sizeof(nonce), 0) != sizeof(nonce))
		return false;

	snprintf(name, sizeof(name), "%016llx", nonce);
	identity = name;
	path = directory + "/" + identity;
	if (!address(path, &addr))
		return false;

	int fd = channel();
	if (fd < 0)
		return false;
	if (bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr))) {
		close(fd);
		return false;
	}
	if (chmod(path.c_str(), 0600) || listen(fd, 8)) {
		close(fd);
		unlink(path.c_str());
		return false;
	}
	listener = fd;
	return true;
}

void PeerSupervision::detach()
{
	if (peer >= 0)
		close(peer);
	peer = -1;
	current = Role::idle;
	remote.clear();
	generation = 0;
	outstanding = false;
}

/** Connect first, then choose. Dead sockets do not count. Never guess among peers. */
std::string PeerSupervision::discover(const std::string &request)
{
	if (listener < 0)
		return "Supervision locale indisponible.";
	if (current != Role::idle)
		return "Supervision déjà en cours.";
	std::string wanted;
	for (size_t start = 0, end; start < request.size(); start = end + 1) {
		end = request.find_first_not_of("0123456789abcdef", start);
		if (end == std::string::npos)
			end = request.size();
		if (end - start == 16) {
			if (!wanted.empty())
				return "Précise une seule session.";
			wanted = request.substr(start, 16);
		}
	}
	DIR *dir = opendir(directory.c_str());
	if (!dir)
		return "Registre de supervision inaccessible.";

	std::vector<std::pair<std::string, int>> live;
	bool uncertain = false;
	while (dirent *entry = readdir(dir)) {
		std::string id = entry->d_name;
		sockaddr_un addr = {};
		if (!identifier(id) || id == identity || (!wanted.empty() && id != wanted) ||
		    !address(directory + "/" + id, &addr))
			continue;
		int fd = channel();
		if (fd < 0) {
			uncertain = true;
			break;
		}
		if (connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr))) {
			if (errno != ENOENT && errno != ECONNREFUSED)
				uncertain = true;
			close(fd);
			continue;
		}
		if (same_user(fd))
			live.emplace_back(id, fd);
		else
			close(fd);
	}
	closedir(dir);

	std::string ids;
	for (auto &[id, fd] : live) {
		ids += " " + id;
		if (!uncertain && live.size() == 1) {
			remote = id;
			peer = fd;
		} else {
			close(fd);
		}
	}
	if (peer < 0)
		return live.empty() && !uncertain ? "Aucune autre session interactive disponible." :
		       "Précise l’identifiant de la session à superviser dans ta demande :" + ids;

	current = Role::connecting;
	deadline = Clock::now() + std::chrono::seconds(60);
	if (!send('H', identity))
		return "Échec de connexion.";
	return "Connexion à " + remote + " en attente de confirmation…";
}

bool PeerSupervision::pending() const
{
	return readable(listener) || readable(peer) ||
	       ((current == Role::connecting || current == Role::accepting) &&
		Clock::now() >= deadline);
}

/** Keep valid UTF-8 boundaries. Peer text must never control a terminal. */
std::string PeerSupervision::clean(const std::string &line, size_t limit)
{
	std::string result;
	for (size_t i = 0; i < line.size() && result.size() < limit;) {
		unsigned char c = line[i++];
		if (c < 128) {
			result += c < 32 || c == 127 ? ' ' : static_cast<char>(c);
			continue;
		}
		size_t count = c < 194 || c > 244 ? 0 : c < 224 ? 1 : c < 240 ? 2 : 3;
		if (!count || i + count > line.size())
			continue;
		size_t n = 0;
		while (n < count && (line[i + n] & 0xc0) == 0x80)
			n++;
		if (n != count)
			continue;
		unsigned char next = line[i];
		if (!((c == 194 && next < 160) || (c == 224 && next < 160) ||
		      (c == 237 && next >= 160) || (c == 240 && next < 144) ||
		      (c == 244 && next >= 144))) {
			if (result.size() + count + 1 > limit)
				break;
			result.append(line, i - 1, count + 1);
		}
		i += count;
	}
	return result;
}

bool PeerSupervision::valid_probe(const std::string &line)
{
	return !line.empty() && line.size() <= 768 && line[0] != '/' && line[0] != '!' &&
	       line[0] != ' ' && clean(line, 768) == line &&
	       line.find("<|") == std::string::npos && line.find("<tool_call") == std::string::npos;
}

bool PeerSupervision::send(char type, const std::string &text)
{
	if (peer < 0)
		return false;
	if (type == 'Q') {
		if (current != Role::supervisor || outstanding || !valid_probe(text))
			return false;
		outstanding = true;
	}
	if (type == 'B')
		generation++;
	std::string packet = std::string("SC1") + type + std::to_string(generation) +
			     " " + clean(text, max_payload);
	if (::send(peer, packet.data(), packet.size(), MSG_NOSIGNAL) !=
	    static_cast<ssize_t>(packet.size())) {
		detach();
		return false;
	}
	return true;
}

PeerSupervision::Event PeerSupervision::receive()
{
	if (readable(listener)) {
		int fd = accept4(listener, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
		if (fd >= 0) {
			if (peer >= 0 || !same_user(fd)) {
				close(fd);
			} else {
				peer = fd;
				current = Role::accepting;
				deadline = Clock::now() + std::chrono::seconds(5);
			}
		}
	}
	if (peer < 0)
		return {};
	auto lost = [this]() -> Event {
		bool silent = current == Role::accepting;
		detach();
		return silent ? Event{} : Event{'X', "Supervision terminée ou cible indisponible."};
	};
	if (!readable(peer)) {
		if ((current == Role::connecting || current == Role::accepting) &&
		    Clock::now() >= deadline)
			return lost();
		return {};
	}

	char buffer[max_payload + 32];
	ssize_t n = recv(peer, buffer, sizeof(buffer), MSG_TRUNC);
	if (n < 6 || n > static_cast<ssize_t>(sizeof(buffer)))
		return lost();
	std::string packet(buffer, n);
	size_t split = packet.find(' ', 4);
	if (!packet.starts_with("SC1") || split == std::string::npos)
		return lost();
	char type = packet[3];
	std::string seq = packet.substr(4, split - 4);
	std::string text = clean(packet.substr(split + 1), max_payload);
	if (current == Role::accepting && type == 'H' && seq == "0" && identifier(text) &&
	    text != identity && send('A', identity)) {
		current = Role::target;
		remote = text;
		return {'A', "Supervision active par " + remote +
			" · prochains échanges partagés · tests sans outils · « arrête la supervision » pour quitter."};
	}
	if (current == Role::connecting && type == 'A' && seq == "0" && remote == text) {
		current = Role::supervisor;
		return {'A', "Prêt à superviser la session " + remote + "."};
	}
	if (current == Role::supervisor && type == 'B' && seq == std::to_string(generation + 1))
		generation++;
	if (current == Role::target && type == 'Q' && valid_probe(text)) {
		if (seq != std::to_string(generation)) {
			send('K', "Test écarté, une requête utilisateur a pris la priorité.");
			return {};
		}
		return {'Q', text};
	}
	if (current == Role::supervisor && seq == std::to_string(generation)) {
		if ((type == 'R' || type == 'K') && outstanding) {
			outstanding = false;
			return {type, text};
		}
		if (type == 'B' || type == 'E' || type == 'T' || type == 'D' || type == 'M')
			return {type, text};
	}
	return lost();
}

bool PeerSupervision::requests_pair(const std::string &line)
{
	return (line.starts_with("supervise ") || line.starts_with("superviser ") ||
		line.starts_with("je veux que tu supervises ") ||
		line.starts_with("tu as la tâche de superviser ") ||
		line.starts_with("tu as la tache de superviser ") ||
		line.starts_with("peux-tu superviser ") || line.starts_with("monitor ")) &&
	       line.find("session") != std::string::npos;
}

bool PeerSupervision::requests_stop(const std::string &line)
{
	return line == "arrête la supervision" || line == "arrete la supervision" ||
	       line == "stop supervision" || line == "déconnecte-toi de la session cible";
}
