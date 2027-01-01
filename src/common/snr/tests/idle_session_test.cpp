/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* A checkpoint-capable session survives an action longer than the frame deadline. */

#include <common/sp_app.h>
#include <common/snr/block.h>

#include <cstdio>
#include <sys/wait.h>
#include <unistd.h>

using namespace snr::block;

SP_PROGRAM int main(void)
{
	sp_init();
	int fds[2], status;
	uint8_t bytes[chain_header_size];
	const Header request = {hello_op, 0, 1, vector_prefill_version};
	Header received;

	if (pipe(fds) < 0)
		return 1;
	BlockProtocol::pack(request, bytes);

	const pid_t child = fork();
	if (child < 0)
		return 1;
	if (!child) {
		close(fds[0]);
		for (unsigned seconds = 31; seconds; seconds = sleep(seconds))
			;
		const ssize_t n = write(fds[1], bytes, sizeof(bytes));

		close(fds[1]);
		_exit(n == sizeof(bytes) ? 0 : 1);
	}

	close(fds[1]);
	const int rc = BlockProtocol::receive(fds[0], &received, vector_prefill_version, true);
	const bool valid = rc == 1 && received.id == request.id &&
			   received.op == request.op && received.version == request.version;
	const int eof = valid ? BlockProtocol::receive(fds[0], &received, vector_prefill_version, true) : -1;

	close(fds[0]);
	if (waitpid(child, &status, 0) != child || !WIFEXITED(status) ||
	    WEXITSTATUS(status) || !valid || eof) {
		fprintf(stderr, "FAIL persistent idle header: %s\n", sp_err_format());
		return 1;
	}
	fprintf(stderr, "PASS: persistent header after 31 seconds and clean EOF\n");
	return 0;
}
