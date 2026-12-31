/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Native pooled GGUF embeddings. A private JSON-lines pipe preserves the loaded
 * weights; no generation, HTTP service, or provider selection is in this worker.
 */

#include <llama.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

static std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text,
					 bool specials, bool parse)
{
	if (text.size() > INT32_MAX)
		throw std::runtime_error("text is too long");
	int32_t n = llama_tokenize(vocab, text.data(), (int32_t)text.size(), nullptr, 0,
				   specials, parse);
	if (n == INT32_MIN || n > 0)
		throw std::runtime_error("tokenization size invalid");
	std::vector<llama_token> tokens((size_t)-n);

	n = llama_tokenize(vocab, text.data(), (int32_t)text.size(), tokens.data(),
			   (int32_t)tokens.size(), specials, parse);
	if (n < 0)
		throw std::runtime_error("tokenization failed");
	tokens.resize((size_t)n);

	return tokens;
}

static std::string detokenize(const llama_vocab *vocab, const json &ids)
{
	const auto tokens = ids.get<std::vector<llama_token>>();

	for (auto id : tokens)
		if (id < 0 || id >= llama_vocab_n_tokens(vocab))
			throw std::runtime_error("invalid token id");
	int32_t n = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(),
				     nullptr, 0, true, false);
	if (n == INT32_MIN || n > 0)
		throw std::runtime_error("detokenization size invalid");
	std::string text((size_t)-n, '\0');

	n = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), text.data(),
			     (int32_t)text.size(), true, false);
	if (n < 0)
		throw std::runtime_error("detokenization failed");
	text.resize((size_t)n);

	return text;
}

/** @brief Encode one whole sequence as the pooled, L2-normalized embedding. */
static std::vector<float> encode(llama_model *model, llama_context *ctx, const std::string &text)
{
	const auto tokens = tokenize(llama_model_get_vocab(model), text, true, true);
	const int dim = llama_model_n_embd_out(model);

	if (tokens.empty() || tokens.size() > llama_n_ctx(ctx) || dim <= 0)
		throw std::runtime_error("embedding input outside the native context");
	auto batch = llama_batch_init((int32_t)tokens.size(), 0, 1);

	for (size_t i = 0; i < tokens.size(); ++i) {
		batch.token[i] = tokens[i];
		batch.pos[i] = (llama_pos)i;
		batch.n_seq_id[i] = 1;
		batch.seq_id[i][0] = 0;
		batch.logits[i] = true;
	}
	batch.n_tokens = (int32_t)tokens.size();
	llama_memory_clear(llama_get_memory(ctx), true);
	const int status = llama_decode(ctx, batch);

	llama_batch_free(batch);
	if (status != 0)
		throw std::runtime_error("native embedding evaluation failed");
	const float *values = llama_get_embeddings_seq(ctx, 0);

	if (!values)
		throw std::runtime_error("model returned no pooled embedding");
	double norm = 0;
	for (int i = 0; i < dim; ++i)
		norm += (double)values[i] * values[i];

	if (!(norm > 0) || !std::isfinite(norm))
		throw std::runtime_error("invalid embedding norm");
	const double scale = 1.0 / std::sqrt(norm);
	std::vector<float> output((size_t)dim);

	for (int i = 0; i < dim; ++i)
		output[i] = (float)(values[i] * scale);

	return output;
}

int main(int argc, char **argv)
{
	if (argc != 4) {
		std::cerr << "usage: spearka-embed-native MODEL.gguf CONTEXT THREADS\n";
		return 2;
	}
	try {
		const int window = std::stoi(argv[2]);
		const int threads = std::stoi(argv[3]);

		if (window < 1 || window > 32768 || threads < 1 || threads > 256)
			throw std::runtime_error("invalid context or CPU thread count");
		llama_backend_init();
		auto params = llama_model_default_params();
		params.n_gpu_layers = 0;
		std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
			llama_model_load_from_file(argv[1], params), llama_model_free);

		if (!model)
			throw std::runtime_error("cannot load embedding GGUF");
		auto cp = llama_context_default_params();
		const int native_window = std::min(window, llama_model_n_ctx_train(model.get()));

		if (native_window <= 0)
			throw std::runtime_error("invalid model context");
		cp.n_ctx = cp.n_batch = cp.n_ubatch = (uint32_t)native_window;
		cp.n_seq_max = 1;
		cp.n_threads = cp.n_threads_batch = threads;
		cp.embeddings = true;
		std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
			llama_init_from_model(model.get(), cp), llama_free);

		if (!ctx || llama_pooling_type(ctx.get()) == LLAMA_POOLING_TYPE_NONE ||
		    llama_pooling_type(ctx.get()) == LLAMA_POOLING_TYPE_RANK)
			throw std::runtime_error("model must provide a pooled embedding");
		const auto *vocab = llama_model_get_vocab(model.get());

		std::cout << json{{"ready",true},{"context",native_window},
				 {"dimension",llama_model_n_embd_out(model.get())}}.dump() << std::endl;
		std::string line;

		while (std::getline(std::cin, line)) {
			json result;
			try {
				const auto request = json::parse(line);
				const auto op = request.at("op").get<std::string>();

				if (op == "tokenize")
					result = {{"tokens",tokenize(vocab, request.at("content"), false, true)}};
				else if (op == "detokenize")
					result = {{"content",detokenize(vocab,request.at("tokens"))}};
				else if (op == "embed") {
					result = {{"data",json::array()}};
					for (const auto &text : request.at("input"))
						result["data"].push_back({{"index",result["data"].size()},
							{"embedding",encode(model.get(),ctx.get(),text)}});
				} else
					throw std::runtime_error("invalid embedding operation");
			} catch (const std::exception &) {
				// No input text is published in an error.
				result = {{"error","native embedding request failed"}};
			}
			std::cout << result.dump(-1,' ',false,json::error_handler_t::replace) << std::endl;
		}
	} catch (const std::exception &e) {
		std::cerr << "SPEARKA embedding: " << e.what() << '\n';
		return 1;
	}
	return 0;
}
