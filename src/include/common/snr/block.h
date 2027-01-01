/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* SNBK binary protocol: the two server stages of the first Qwen4exp blocks, one token at a time. */

#ifndef SNR_BLOCK_H
#define SNR_BLOCK_H

#include <common/sp_core.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace snr::block {

/* "SNBK" and "QBL0". Neither is a QFF1 value, so the two protocols refuse each other. */

constexpr uint32_t protocol_magic = 0x534e424b;
constexpr uint32_t protocol_version = 1;
constexpr uint32_t graph_id = 0x51424c30;

/*
 * Version 2, graph "QBL1", runs several blocks in turn on one connection. Its header
 * adds the block and the position. A peer accepts one version only.
 */

constexpr uint32_t chain_version = 2;
constexpr uint32_t chain_graph_id = 0x51424c31;

/*
 * Version 3, graph "QBL2", runs the first 1 to main_blocks blocks, with linear or full
 * attention: the model of the worker tells which. The cache of a full-attention block has
 * a fixed size, so the two sides must agree on the largest number of tokens. The header
 * is that of version 2.
 */

constexpr uint32_t prefix_version = 3;
constexpr uint32_t prefix_graph_id = 0x51424c32;
constexpr uint32_t max_context = 4096;

/* Version 4 keeps the header, but permits 1 to 8 consecutive rows per stage.
 * The whole batch traverses a block before moving to the next block. */
constexpr uint32_t batch_version = 4;
constexpr uint32_t batch_graph_id = 0x51424c33;
constexpr uint32_t max_batch_rows = 8;
constexpr uint32_t max_batch_context = 8192; /* v4 */
constexpr uint32_t max_persistent_context = 1048576;
/* Version 5 adds bounded, connection-local transformer checkpoints. Slot zero
 * is the implicit empty state; slots 1..4 can be overwritten. */
constexpr uint32_t checkpoint_version = 5;
constexpr uint32_t checkpoint_graph_id = 0x51424c34;
constexpr uint32_t checkpoint_slots = 4;
/* Version 6 is wire-compatible in layout, but explicitly negotiates wider frames.
 * Legacy v4/v5 retain their original eight-row limit and capability IDs. */
constexpr uint32_t wide_checkpoint_version = 6;
constexpr uint32_t wide_checkpoint_graph_id = 0x51424c35;
constexpr uint32_t max_wide_batch_rows = 32;
/* Version 7 negotiates up to 128 lossless FP32 activation rows per stage.
 * Previous peers retain their exact negotiated limits. */
constexpr uint32_t large_checkpoint_version = 7;
constexpr uint32_t large_checkpoint_graph_id = 0x51424c36;
constexpr uint32_t max_large_batch_rows = 128;
/* v8 preserves block 0 and local PLE, then groups blocks 1..39 on the worker. */
constexpr uint32_t grouped_checkpoint_version = 8;
constexpr uint32_t grouped_checkpoint_graph_id = 0x51424c37;
/* v9 keeps all of block 0 on the client. */
constexpr uint32_t local_first_version = 9;
constexpr uint32_t local_first_graph_id = 0x51424c38;
/* v10 verifies a bounded local draft, retaining the first committed row for rollback. */
constexpr uint32_t speculative_version = 10;
constexpr uint32_t speculative_graph_id = 0x51424c39;
/* v11 negotiates up to 512 FP32 rows and last-row-only prefill replies. */
constexpr uint32_t vector_prefill_version = 11;
constexpr uint32_t vector_prefill_graph_id = 0x51424c3a;
constexpr uint32_t max_vector_batch_rows = 512;
constexpr uint32_t trial_slot = checkpoint_slots + 1;
/* Long sessions can roll back the current branch without duplicating the KV cache. */
constexpr uint32_t rolling_slot = trial_slot + 1;
constexpr uint32_t max_trial_rows = 5;
constexpr bool local_first(uint32_t version)
{
	return version == local_first_version || version == speculative_version || version == vector_prefill_version;
}
constexpr bool grouped_version(uint32_t version)
{
	return version == grouped_checkpoint_version || local_first(version);
}
constexpr bool checkpointed_version(uint32_t version)
{
	return version == checkpoint_version || version == wide_checkpoint_version ||
	       version == large_checkpoint_version || grouped_version(version);
}
constexpr uint32_t context_capacity(uint32_t version)
{
	return checkpointed_version(version) ? max_persistent_context :
	       (version == batch_version ? max_batch_context : max_context);
}
constexpr bool batched_version(uint32_t version)
{
	return version == batch_version || checkpointed_version(version);
}
constexpr uint32_t batch_capacity(uint32_t version)
{
	return version == vector_prefill_version ? max_vector_batch_rows :
	       (version == large_checkpoint_version || grouped_version(version)) ? max_large_batch_rows :
	       (version == wide_checkpoint_version ? max_wide_batch_rows : max_batch_rows);
}

/* The reference model has 40 main blocks. The MTP blocks, after them, have no place here. */

constexpr uint32_t main_blocks = 40;
constexpr uint32_t max_position = INT32_MAX;

constexpr uint32_t model_block = 0;
constexpr uint32_t hidden = 2048;
constexpr uint32_t frame_tokens = 1;

constexpr uint32_t hello_op = 1;
constexpr uint32_t attention_op = 2;
constexpr uint32_t moe_op = 3;
constexpr uint32_t checkpoint_op = 4;
constexpr uint32_t restore_op = 5;
constexpr uint32_t grouped_op = 6;
constexpr uint32_t trial_op = 7;
constexpr uint32_t prefill_op = 8; /* All input rows; only the last output row. */
constexpr bool residual_op(uint32_t op) { return op == grouped_op || op == trial_op || op == prefill_op; }
constexpr uint32_t response_bit = 0x80000000;

constexpr uint32_t backend_cpu = 1;
constexpr uint32_t backend_cuda = 2;

constexpr size_t header_size = 24;
constexpr size_t chain_header_size = 32;
constexpr size_t caps_size = 20;
constexpr size_t prefix_caps_size = 24;
constexpr size_t row_size = hidden * frame_tokens * sizeof(float);
constexpr uint32_t grouped_streams = 4;
constexpr size_t grouped_row_size = grouped_streams * row_size;

/**
 * @brief What a peer runs on one connection: the blocks 0 to blocks - 1.
 *
 * The default is version 1, which has block 0 only. The context is the largest number of
 * tokens of the sequence in versions 3 and 4, and 0 in the older versions.
 */

struct Mode {
	uint32_t version = protocol_version;
	uint32_t blocks = 1;
	uint32_t context = 0;
};

/** @brief Decoded SNBK frame header. The layer and the position are 0 in version 1. */

struct Header {
	uint32_t op;
	uint32_t size;
	uint64_t id;
	uint32_t version = protocol_version;
	uint32_t layer = 0;
	uint32_t position = 0;
};

/**
 * @brief Order of the requests of one connection.
 *
 * A hello, then for each token an attention and a MoE request for each block, in
 * block order. The first id is 1 and each request adds 1. From version 2 on, the
 * position is that of the token, from 0. In version 3, it stays below the context.
 * The first refusal is final.
 */

class Session
{
	enum class Phase {
		HELLO,
		ATTENTION,
		MOE,
		GROUPED,
		FAILED
	};

	Mode mode;
	Phase phase = Phase::HELLO;
	uint64_t last = 0;
	uint32_t layer = 0;
	uint32_t position = 0;
	uint32_t batch_rows = 1;
	std::array<uint32_t, rolling_slot + 1> saved = {};

public:
	/** @brief Starts a connection. The mode must be a valid one. */

	explicit Session(const Mode &selected = {});

	/**
	 * @brief Accepts the next request and advances.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a field is not the expected one, or if the context is full.
	 */

	int accept(const Header &header);

	/**
	 * @brief Checks that the stream may end here: after the hello, between two tokens.
	 * @return 0, or -1 with pending error.
	 * @exception OSError if it may not.
	 */

	int finish(void);

	/** @brief Refuses every later request, after an error outside the request order. */

	void fail(void);
};

/**
 * @brief The computations behind the protocol.
 *
 * They own the state of the sequence, one for each block. The layer is always
 * below the number of blocks of the mode.
 */

class Stages
{
protected:
	~Stages() = default;

public:
	/** @brief Computes the token mixer and advances its state. @return 0, or -1 with pending error. */

	virtual int attention(uint32_t layer, const std::vector<float> &row,
			      std::vector<float> *result) = 0;

	/** @brief Computes the mixture of experts. @return 0, or -1 with pending error. */

	virtual int experts(uint32_t layer, const std::vector<float> &row,
			    std::vector<float> *result) = 0;
	/** @brief Saves/restores the entire sequence at a token boundary (v5 and later). */
	virtual int checkpoint(uint32_t slot, uint32_t position);
	virtual int restore(uint32_t slot, uint32_t position);
	/** @brief Runs the remaining blocks on four residual streams (v8 only). */
	virtual int grouped(const std::vector<std::vector<float>> &rows,
			    std::vector<std::vector<float>> *results);

};

/** @brief SNBK frames over a pair of byte streams. */

class BlockProtocol
{
public:
	/**
	 * @brief Gives the only body size allowed for an operation, request or response.
	 * @param version  Only the size of the hello response depends on it.
	 * @return The size, or -1 with pending error.
	 * @exception ValueError if the operation is unknown.
	 */

	static int body_size(uint32_t op, uint32_t version = protocol_version);

	/**
	 * @brief Checks a mode.
	 *
	 * Version 1 has one block. The others have 1 to main_blocks, and version 3 also has a
	 * context of 1 to max_context tokens.
	 *
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the mode is another one.
	 */

	static int check_mode(const Mode &mode);

	/** @brief Gives the bytes of a header: header_size or chain_header_size. */

	static size_t header_length(uint32_t version);

	/** @brief Writes the header_length() bytes of a header, for its version. */

	static void pack(const Header &header, uint8_t *out);

	/**
	 * @brief Reads and checks the header_length() bytes of a header.
	 * @param version  The only version accepted.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError for a wrong magic, version, operation, size, id, layer or
	 *                       position.
	 */

	static int parse(const uint8_t *in, Header *header, uint32_t version = protocol_version);

	/**
	 * @brief Receives a checked header.
	 * @param version  The only version accepted. Another one is refused at once, without
	 *                 waiting for the end of a longer header.
	 * @param wait_idle  Wait for the first byte of a request while preserving an idle session.
	 * @return 1, 0 on an end of stream before the header, or -1 with pending error.
	 * @exception ValueError if the header is invalid.
	 * @exception OSError on timeout, truncation or I/O error.
	 */

	static int receive(int fd, Header *header, uint32_t version = protocol_version,
			   bool wait_idle = false);

	/**
	 * @brief Receives the body of an attention or MoE frame.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a value is not finite.
	 * @exception OSError on timeout, truncation or I/O error.
	 */

	static int receive_row(int fd, std::vector<float> *row);

	/** @brief Receives all rows of a checked frame before executing any stage. */

	static int receive_rows(int fd, uint32_t count, std::vector<std::vector<float>> *rows,
				uint32_t streams = 1);

	/**
	 * @brief Sends one frame.
	 * @param header  Fields of the frame. The size is that of the body.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the frame is invalid; nothing is sent.
	 * @exception OSError on timeout or I/O error.
	 */

	static int send(int fd, Header header, const std::vector<uint8_t> &body);

	/** @brief Sends one row of finite values. The result and the errors are those of send(). */

	static int send_row(int fd, const Header &header, const std::vector<float> &row);

	/**
	 * @brief Serves one connection until its end or the first error.
	 *
	 * No error frame exists: after a failure, the caller must close the streams.
	 *
	 * @param backend  backend_cpu or backend_cuda, for the capabilities.
	 * @param mode     The version and the blocks that the stages hold.
	 * @return 0 if the stream ends between two tokens, -1 with pending error otherwise.
	 * @exception ValueError if the mode, a request or a result is invalid.
	 * @exception OSError if the stream is broken or ends elsewhere.
	 */

	static int serve(int in, int out, uint32_t backend, Stages *stages, const Mode &mode = {});
};

/**
 * @brief The requesting side of one connection, in the order of Session.
 *
 * Any error is final: later calls fail too.
 */

class BlockClient
{
	int in;
	int out;
	Mode mode;
	uint64_t last = 0;
	Session session;

	int request(const Header &header, const std::vector<uint8_t> &body);
	int reply(const Header &asked);

public:
	/* Bytes of the complete frames, headers included. */

	uint64_t sent = 0;
	uint64_t received = 0;

	/** @brief Uses two distinct descriptors, which may refer to the same socket. */

	BlockClient(int input, int output, const Mode &selected = {});

	/**
	 * @brief Sends the hello and checks the capabilities.
	 *
	 * The worker must hold exactly the blocks of the mode, with the same context.
	 *
	 * @param seconds  Longest wait for the answer: the worker loads its weights first.
	 * @param backend  Receives backend_cpu or backend_cuda.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the mode, the answer or a capability is not a valid one.
	 * @exception OSError on timeout, end of stream or I/O error.
	 */

	int hello(unsigned seconds, uint32_t *backend);

	/**
	 * @brief Runs one remote stage on one row.
	 *
	 * @param op        attention_op, then moe_op, for each block of each token.
	 * @param layer     Block, from 0.
	 * @param position  Position of the token, from 0. Version 1 does not send it.
	 * @param row       Block input, hidden finite values.
	 * @param result    Receives the stage output, hidden finite values.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the order, the row or the answer is invalid.
	 * @exception OSError on timeout, end of stream or I/O error.
	 */

	int exchange(uint32_t op, uint32_t layer, uint32_t position, const std::vector<float> &row,
		     std::vector<float> *result);

	/** @brief Saves or restores a connection-local sequence checkpoint. */
	int control(uint32_t op, uint32_t slot, uint32_t position);

	/** @brief Exchanges a bounded batch of consecutive rows (version 4 only). */

	int exchange_rows(uint32_t op, uint32_t layer, uint32_t position,
			  const std::vector<std::vector<float>> &rows,
			  std::vector<std::vector<float>> *results);

	/**
	 * @brief Closes the output, then waits for the worker to end the stream.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the worker sends another frame.
	 * @exception OSError if a token is not complete, or on timeout or I/O error.
	 */

	int finish(void);
	bool compact_prefill() const { return mode.version == vector_prefill_version; }
	bool grouped_mode(void) const { return grouped_version(mode.version); }
};

}

#endif
