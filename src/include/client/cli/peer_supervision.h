/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
#pragma once

#include <chrono>
#include <string>

/** One private local channel per interactive chat. Only the UI thread owns it. */
class PeerSupervision {
public:
	enum class Role { idle, connecting, accepting, supervisor, target };
	struct Event {
		char type = 0;
		std::string text;
	};

	/** Set only while routing a paired human turn on this UI thread. */
	inline static thread_local PeerSupervision *active_turn = nullptr;
	PeerSupervision() = default;
	~PeerSupervision();
	PeerSupervision(const PeerSupervision &) = delete;
	PeerSupervision &operator=(const PeerSupervision &) = delete;

	bool open(const char *state);
	std::string discover(const std::string &request);
	void detach();
	bool pending() const;
	Event receive();
	bool send(char type, const std::string &text);
	Role role() const { return current; }
	const std::string &id() const { return identity; }
	static bool requests_pair(const std::string &line);
	static bool requests_stop(const std::string &line);
	static bool valid_probe(const std::string &line);
	static std::string clean(const std::string &line, size_t limit);

private:
	using Clock = std::chrono::steady_clock;
	int listener = -1, peer = -1;
	Role current = Role::idle;
	std::string directory, identity, path, remote;
	Clock::time_point deadline;
	unsigned long long generation = 0;
	bool outstanding = false;
};
