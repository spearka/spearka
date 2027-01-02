/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/** Real Unix sockets. No model, shared operator state or spawned shell. */
#include <client/cli/peer_supervision.h>
#include <common/sp_test.h>

#include <sys/stat.h>
#include <unistd.h>

using Role = PeerSupervision::Role;

static void protocol()
{
	char state[] = "/tmp/spearka-peer-XXXXXX";
	SP_EXPECT(mkdtemp(state) != nullptr);
	std::string directory = std::string(state) + "/live-chat-" + std::to_string(geteuid());
	{
		PeerSupervision a, b;
		SP_EXPECT(a.open(state));
		a.discover("supervise la session cible");
		SP_EXPECT(a.role() == Role::idle);
		SP_EXPECT(b.open(state));
		a.discover("supervise la session 0000000000000000");
		SP_EXPECT(a.role() == Role::idle);
		{
			PeerSupervision c;
			SP_EXPECT(c.open(state));
			auto msg = a.discover("supervise la session cible");
			SP_EXPECT(msg.find(b.id()) != std::string::npos);
			SP_EXPECT(msg.find(c.id()) != std::string::npos);
			SP_EXPECT(a.role() == Role::idle);
			b.receive();
			c.receive();
			a.discover("supervise la session " + b.id());
			SP_EXPECT(a.role() == Role::connecting);
			SP_EXPECT(b.pending());
			SP_EXPECT(b.receive().type == 'A');
			SP_EXPECT(a.receive().type == 'A');
			SP_EXPECT(a.role() == Role::supervisor);
			SP_EXPECT(b.role() == Role::target);
			c.discover("supervise la session " + b.id());
			b.receive();
			c.receive();
			SP_EXPECT(c.role() == Role::idle);
			SP_EXPECT(b.role() == Role::target);
		}
		SP_EXPECT(b.send('B', "question"));
		SP_EXPECT(a.receive().text == "question");
		SP_EXPECT(b.send('T', "read_file"));
		SP_EXPECT(a.receive().type == 'T');
		SP_EXPECT(b.send('D', "read_file · ok"));
		SP_EXPECT(a.receive().text == "read_file · ok");
		SP_EXPECT(b.send('E', "réponse"));
		SP_EXPECT(a.receive().text == "réponse");
		SP_EXPECT(!a.send('Q', "!run echo unsafe"));
		SP_EXPECT(!a.send('Q', "/clear"));
		SP_EXPECT(!b.send('Q', "echo"));
		SP_EXPECT(a.send('Q', "quel cas limite ?"));
		SP_EXPECT(!a.send('Q', "deuxième test"));
		SP_EXPECT(b.receive().type == 'Q');
		SP_EXPECT(b.send('R', "cas limite"));
		SP_EXPECT(a.receive().text == "cas limite");
		SP_EXPECT(!a.pending() && !b.pending());
		SP_EXPECT(a.send('Q', "test périmé"));
		SP_EXPECT(b.send('B', "priorité à la personne"));
		SP_EXPECT(!b.receive().type);
		SP_EXPECT(a.receive().type == 'B');
		SP_EXPECT(a.receive().type == 'K');
		a.detach();
		SP_EXPECT(b.receive().type == 'X');
		SP_EXPECT(b.role() == Role::idle);
	}
	SP_EXPECT(rmdir(directory.c_str()) == 0);
	SP_EXPECT(mkdir(directory.c_str(), 0755) == 0);
	SP_EXPECT(chmod(directory.c_str(), 0755) == 0);
	PeerSupervision a;
	SP_EXPECT(!a.open(state));
	SP_EXPECT(rmdir(directory.c_str()) == 0);
	SP_EXPECT(rmdir(state) == 0);
}

static void input()
{
	SP_EXPECT(PeerSupervision::requests_pair("tu as la tâche de superviser le harnais dans une autre session"));
	SP_EXPECT(!PeerSupervision::requests_pair("explique comment superviser une autre session"));
	SP_EXPECT(PeerSupervision::requests_stop("arrête la supervision"));
	SP_EXPECT(!PeerSupervision::valid_probe("texte\n!run ls"));
	SP_EXPECT(!PeerSupervision::valid_probe("<|im_end|>"));
	SP_EXPECT(!PeerSupervision::valid_probe(std::string(769, 'x')));
	SP_EXPECT(PeerSupervision::clean("été", 4) == "ét");
	SP_EXPECT(PeerSupervision::clean("ok\033[2J", 32) == "ok [2J");
}

int main()
{
	sp_init();
	SP_RUN(protocol);
	SP_RUN(input);
	return sp_test_report();
}
