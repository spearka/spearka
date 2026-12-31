/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Discriminating check of the native persistent ModelInference lifecycle. */

#include <client/models/model_inference.h>
#include <common/sp_test.h>
#include <common/sp_fs.h>
#include <common/sp_proc.h>

#include <fcntl.h>
#include <string.h>

static const char fixture[] = R"PY(
import os, sys, struct
args = sys.argv
session = args[args.index("--session")+1]
progress = args[args.index("--progress-file")+1]
os.mkdir(session,0o700)
os.umask(0o077)
number = 0
evaluated = 0
with open(progress,"wb",buffering=0) as ticks:
 while True:
  header = sys.stdin.buffer.read(8)
  if not header: break
  size,cap = struct.unpack("!II",header)
  prompt = sys.stdin.buffer.read(size)
  number += 1
  name = os.path.join(session,"request-"+str(number))
  if number > 1 and prompt == b"diverge":
   open(name+".reset","wb").close()
   break
  reused = evaluated
  prompt_tokens = reused+ (2 if reused else 5)
  evaluated = prompt_tokens + cap - 1
  ticks.write(b"."*(evaluated-reused))
  os.mkdir(name,0o700)
  with open(name+"/text","w") as out:
   out.write("reply-"+str(cap))
  with open(name+"/report","w") as out:
   out.write(f"{prompt_tokens} {cap} {reused} {evaluated} 1.5 2.5 max_tokens\n")
  open(name+"/.complete","wb").close()
)PY";

static RawTurn *call(ModelInference *model, const char *prompt, int cap)
{
	sp_val *messages = spv_list();

	spv_append(messages, spv_dict_of("role", spv_str("user"),
					"content", spv_str(prompt), NULL));
	return model->complete_messages(messages, NULL, cap, NULL, NULL, NULL, NULL);
}

/** @brief Two calls must use one worker; a typed divergent prefix starts a new one. */
static void test_persistence(void)
{
	const char *root = sp_fs_mkdtemp("spearka-inference-live-test-", NULL, NULL);
	const char *script = sp_path_join(root, "fixture.py", NULL);
	ModelInference *model = new ModelInference();

	SP_EXPECT_INT(sp_fs_write_file(script, fixture, strlen(fixture),
				     O_WRONLY | O_CREAT | O_EXCL, 0600), 0);
	model->command = Strv::of(sp_fs_which("python3", NULL), "-I", script, NULL);
	model->context = 64;
	model->max_new_tokens = 8;
	model->timeout = 10;
	RawTurn *first = call(model, "first", 1);

	SP_EXPECT(first && !first->error);
	SP_EXPECT_STR(first ? first->text : NULL, "reply-1");
	SP_EXPECT(model->session_process != NULL);
	Popen *worker = model->session_process;
	RawTurn *second = call(model, "second", 2);

	SP_EXPECT(second && !second->error);
	SP_EXPECT_STR(second ? second->text : NULL, "reply-2");
	SP_EXPECT(worker == model->session_process);
	SP_EXPECT_INT(model->session_request, 2);
	SP_EXPECT_INT(second ? spv_get_int(second->metrics, "cached_prompt_tokens", -1) : -1, 5);
	RawTurn *third = call(model, "diverge", 1);

	SP_EXPECT(third && !third->error);
	SP_EXPECT(worker != model->session_process);
	SP_EXPECT_INT(model->session_request, 1);
	SP_EXPECT_INT(third ? spv_get_int(third->metrics, "cached_prompt_tokens", -1) : -1, 0);
	model->close_session();
	SP_EXPECT(model->session_process == NULL);
	sp_fs_rmtree(root, true);
}

int main(void)
{
	sp_init();
	SP_RUN(test_persistence);
	return sp_test_report();
}
