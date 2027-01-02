/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
#pragma once

#include <client/cli/peer_supervision.h>

class ModelInference;
class TaskResult;

/** UI-side policy. Never feed a peer packet to the local command interpreter. */
class LiveSupervision {
public:
	PeerSupervision channel;
	bool handle(const char *input);
	void dispatch(ModelInference *backend);
	void begin(const char *prompt);
	void finish(const TaskResult *result);

private:
	bool auto_test = false;
	bool observing = false;
	double started = 0;
	std::string question, observations, trial;
};
