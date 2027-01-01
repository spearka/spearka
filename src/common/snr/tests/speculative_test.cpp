/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Speculative continuation, partial rejection, and protocol boundaries. */

#include <common/sp_app.h>
#include <common/snr/block.h>
#include <common/snr/generation.h>
#include <cstdio>

using namespace snr::block;
using namespace snr::generation;
using Tokens = std::vector<int32_t>;
using Row = std::vector<float>;

static int failures;

static void check(bool ok, const char *what)
{
	if (!ok) {
		fprintf(stderr, "FAIL %s %s\n", what, sp_err_format());
		failures++;
	}
	sp_err_clear();
}

/** @brief Model that forces an exact match, a mismatch or a stop inside the draft. */
class Fixture final : public Engine
{
public:
	unsigned limit = 0, trials = 0, rewinds = 0;
	Tokens seen, script;
	bool random_tail = false;

	int tokenize(const std::string &, bool, Tokens *) override { return 0; }
	int begin() override { return 0; }
	int end() override { return 0; }
	int piece(int32_t, std::string *) const override { return 0; }
	bool is_eog(int32_t token) const override { return token == 7; }
	unsigned draft_limit() const override { return limit; }

	int step(int32_t token, uint32_t position, Row *row) override
	{
		check(position == seen.size(), "consecutive input positions");
		seen.push_back(token);
		row->assign(8, -100.0f);
		if (position < script.size())
			(*row)[script[position]] = 100.0f;
		else if (random_tail)
			(*row)[0] = (*row)[1] = 0;
		else
			(*row)[7] = 100.0f;
		return 0;
	}

	int verify(const Tokens &draft, uint32_t position, std::vector<Row> *rows) override
	{
		trials++;
		rows->resize(draft.size());
		for (size_t i = 0; i < draft.size(); i++)
			step(draft[i], position + static_cast<uint32_t>(i), &(*rows)[i]);
		return 0;
	}

	int rollback(uint32_t position) override
	{
		rewinds++;
		check(position < seen.size(), "rollback removes speculative inputs");
		seen.resize(position);
		return 0;
	}
};

static void compare(int32_t second, bool sampled, unsigned capacity, unsigned cap, bool trial)
{
	const Tokens prompt = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3};
	Fixture scalar, draft;
	scalar.script.resize(prompt.size() - 1, 0);
	scalar.script.insert(scalar.script.end(), {4, 5, second});
	draft.script = scalar.script;
	scalar.random_tail = draft.random_tail = sampled;
	draft.limit = 2;
	Options opts;
	opts.sampling = sampled ? "harness" : "greedy";
	opts.temperature = "1";
	opts.seed = "1234";
	opts.context = capacity;
	opts.max_new_tokens = cap;
	ResumeResult a, b;
	check(!resume(opts, &scalar, {}, prompt, &a, -1), "reference completion");
	check(!resume(opts, &draft, {}, prompt, &b, -1), "trial completion");
	check(a.chosen == b.chosen && a.last_logits == b.last_logits &&
	      a.stop == b.stop && a.evaluated == b.evaluated && scalar.seen == draft.seen,
	      "selection, stop and sequence are unchanged");
	check((draft.trials > 0) == trial, "trial respects completion budget");
	if (trial && second != 6)
		check(draft.rewinds == 1, "reject the second prediction exactly once");
}

static void protocol()
{
	const uint32_t v = speculative_version;
	const Mode mode = {v, main_blocks, 128};
	Session s(mode);
	check(!s.accept({hello_op, 0, 1, v}), "hello");
	check(!s.accept({grouped_op, grouped_row_size, 2, v, 1, 0}), "ordinary input");
	check(!s.accept({checkpoint_op, 0, 3, v, 4, 1}), "prefix snapshot");
	check(!s.accept({trial_op, 3 * grouped_row_size, 4, v, 1, 1}), "draft");
	check(!s.accept({restore_op, 0, 5, v, trial_slot, 2}), "rollback");
	check(!s.accept({grouped_op, grouped_row_size, 6, v, 1, 2}), "continue");
	check(!s.accept({restore_op, 0, 7, v, 4, 1}), "prefix survived");
	check(s.accept({restore_op, 0, 8, v, trial_slot, 2}) < 0, "stale rollback rejected");
	for (const auto &bad : {Header{trial_op, grouped_row_size, 2, v, 1, 0},
				Header{trial_op, (max_trial_rows + 1) * grouped_row_size, 2, v, 1, 0},
				Header{trial_op, 2 * grouped_row_size, 2, v, 0, 0},
				Header{restore_op, 0, 2, v, trial_slot, 1}}) {
		Session rejected(mode);
		check(!rejected.accept({hello_op, 0, 1, v}) && rejected.accept(bad) < 0, "bad trial frame");
	}
	check(BlockProtocol::body_size(trial_op, local_first_version) < 0, "v9 refuses v10 operations");
}

SP_PROGRAM int main(void)
{
	sp_init();
	protocol();
	compare(6, false, 32, 8, true);
	compare(0, false, 32, 8, true);
	compare(7, false, 32, 8, true);
	compare(0, true, 32, 12, true);
	compare(6, false, 12, 8, false);
	compare(6, false, 32, 2, false);
	fprintf(stderr, "SNR speculative decoding: %d failure(s)\n", failures);
	return failures ? 1 : 0;
}
