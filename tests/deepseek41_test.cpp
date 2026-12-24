/* deepseek41_test.cpp -- DeepSeek-V4.1's declared caches under --kv-cache-dtype, asserted statically
 * against the recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include <cmath>
#include <cstring>
#include <map>
#include <string>

/* ==================================================================== the plugin under test */

/* The recording fake logs uploads. Model the output and checkpoint row readbacks too. */
namespace deepseek41 {
static int rad_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream stream) {
    const auto* ctx = static_cast<const RadCtx*>(stream);
    if (ctx && ctx->batch && src && bytes == sizeof(int32_t) &&
        (src == ctx->batch->out_ids || src == ctx->batch->checkpoint_tok)) {
        std::memcpy(dst, src, sizeof(int32_t));
        return RAD_OK;
    }
    return ::rad_memcpy_async(dst, src, bytes, stream);
}
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../arch/deepseek41/deepseek41.cpp"
#pragma GCC diagnostic pop

namespace {

/* A small DeepSeek-V4.1 in llama.cpp's GGUF keys: three layers at compress ratios 0, r, r (the kv
 * and index source at layer 1), the 512-wide latent and 128-wide index keys the kernels serve,
 * everything else narrow (an expert whole 128 x 128 scale blocks on each of three ranks). Two
 * output groups, so a third rank is attention-zero. One ratio a model: the recording builder has
 * one block size for every group, and a compressed group's must be its ratio. */
struct Ds41Meta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta meta{};
    /* `vision_cfg`: the config's vision_config stated, as in a container converted without the
     * tower's weights. `dspark`: one DSpark stage (blk.3) proposing blocks of 3, fed from layers
     * 1 and 2. `n_layer`: layers at ratios 0, r, r, ... (the decode-switch tests take 4).
     * `engram`: an Engram block at layer 1 (2-grams and 3-grams, two heads each, 32 wide). */
    explicit Ds41Meta(int r, bool vision_cfg = false, bool dspark = false, int n_layer = 3,
                      bool engram = false, int stages = 1, int block = 3) {
        std::string ratios = "0";
        for (int l = 1; l < n_layer; ++l) ratios += "," + std::to_string(r);
        const std::string layers = std::to_string(n_layer);
        const std::pair<const char*, const char*> kv[] = {
            { "deepseek41.block_count", layers.c_str() },
            { "deepseek41.embedding_length", "256" },
            { "deepseek41.attention.head_count", "4" },
            { "deepseek41.attention.key_length", "512" },
            { "deepseek41.rope.dimension_count", "64" },
            { "deepseek41.attention.q_lora_rank", "64" },
            { "deepseek41.attention.output_group_count", "2" },
            { "deepseek41.attention.output_lora_rank", "64" },
            { "deepseek41.attention.sliding_window", "128" },
            { "deepseek41.expert_count", "12" },
            { "deepseek41.expert_used_count", "2" },
            { "deepseek41.expert_feed_forward_length", "384" },
            { "deepseek41.hyper_connection.count", "4" },
            { "deepseek41.hyper_connection.sinkhorn_iterations", "3" },
            { "deepseek41.hyper_connection.epsilon", "1e-6" },
            { "deepseek41.attention.indexer.head_count", "4" },
            { "deepseek41.attention.indexer.key_length", "128" },
            { "deepseek41.attention.indexer.top_k", "64" },
            { "deepseek41.attention.compress_rope_freq_base", "160000" },
            { "deepseek41.attention.compress_ratios", ratios.c_str() },
            { "deepseek41.attention.kv_source_layers", "1" },
            { "deepseek41.attention.indexer.source_layers", "1" },
        };
        for (const auto& e : kv) { k.push_back(e.first); v.push_back(e.second); }
        if (vision_cfg) { k.push_back("vision_config.hidden_size"); v.push_back("1152"); }
        if (dspark) {
            const std::string ns = std::to_string(stages), size = std::to_string(block);
            const std::pair<const char*, const char*> dk[] = {
                { "deepseek41.nextn_predict_layers", ns.c_str() },
                { "deepseek41.dspark.block_size", size.c_str() },
                { "deepseek41.dspark.noise_token_id", "5" },
                { "deepseek41.dspark.target_layers", "1,2" },
                { "deepseek41.dspark.markov_rank", "32" },
            };
            for (const auto& e : dk) { k.push_back(e.first); v.push_back(e.second); }
        }
        if (engram) {
            const std::pair<const char*, const char*> ek[] = {
                { "deepseek41.ple.layers", "1" },
                { "deepseek41.ple.ngram_size", "3" },
                { "deepseek41.ple.heads_per_ngram", "2" },
                { "deepseek41.embedding_length_per_layer_input", "32" },
                { "deepseek41.engram.pad_token_id", "0" },
                { "deepseek41.ple.head_vocab_sizes", "16,16,16,16" },
            };
            for (const auto& e : ek) { k.push_back(e.first); v.push_back(e.second); }
        }
        for (size_t i = 0; i < k.size(); ++i) { kp.push_back(k[i].c_str()); vp.push_back(v[i].c_str()); }
        meta.arch_id = "deepseek41";
        meta.n_layers = n_layer;
        meta.n_embd = 256;
        meta.n_head = 4;
        meta.n_head_kv = 1;
        meta.head_dim = 512;
        meta.n_vocab = 1200;
        meta.n_expert = 12;
        meta.n_expert_used = 2;
        meta.n_expert_shared = 1;
        meta.rms_eps = 1e-6f;
        meta.rope_theta = 10000.0f;
        meta.n_kv = (int)kp.size();
        meta.kv_key = kp.data();
        meta.kv_val = vp.data();
    }
};

/* The routed experts as plain bf16 planes: the bf16 grouped GEMMs on the bf16 activation. */
void ds41_encs(RadBuilder& b) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    b.encs = { { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain } };
}

RadBuildCtx ds41_ctx(int kv_dtype, int rank, int world) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = 64;
    c.max_seqs = 2;
    c.max_ctx = 4096;
    c.max_spec = 0;
    c.kv_dtype = kv_dtype;
    return c;
}

/* Ops of a sizing declare at `R` tokens that differ from the real declare's: another op at the same
 * index, or a fixed parameter that moved (a capacity -- qsa_work's work -- may only be no larger),
 * as the core checks them. Each is printed. */
int ops_differing(const RadBuilder& full, const RadBuilder& small, int64_t R) {
    if (small.ops.size() != full.ops.size()) {
        fprintf(stderr, "    R %lld: %zu ops, real %zu\n", (long long)R, small.ops.size(), full.ops.size());
        return 1;
    }
    int differ = 0;
    for (size_t i = 0; i < full.ops.size(); ++i) {
        if (small.ops[i].op != full.ops[i].op) {
            fprintf(stderr, "    R %lld: op %zu is '%s', real '%s'\n", (long long)R, i, small.ops[i].op.c_str(),
                    full.ops[i].op.c_str());
            ++differ;
            continue;
        }
        if (small.ops[i].p.size() != full.ops[i].p.size()) {
            ++differ;
            continue;
        }
        for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
            const RecParam& a = full.ops[i].p[k];
            const RecParam& b = small.ops[i].p[k];
            if (a.kind == RAD_P_RANGE) continue;
            if (full.ops[i].op == "qsa_work" && a.key == "work" && b.ival <= a.ival) continue;
            if (a.ival != b.ival || a.sval != b.sval || a.dval != b.dval) {
                fprintf(stderr, "    R %lld: op %zu '%s' param '%s': %lld real, %lld small\n", (long long)R, i,
                        full.ops[i].op.c_str(), a.key.c_str(), a.ival, b.ival);
                ++differ;
            }
        }
    }
    return differ;
}

}  // namespace

/* --kv-cache-dtype fp8 narrows the compressed latent and index-key groups alone to block-scaled
 * E4M3 entries: each group is E4M3 at the entry's bytes (544 latent, 144 index keys, over 2r halves
 * of the r slots of a block), every entry_store packs in its group's format and every reader
 * (attn_sparse_sink at ratio > 0, index_score) names it. The window and the compressor's tail keep
 * bf16 and f32, and bf16 (or no dtype) declares the bf16 groups with no format anywhere. The
 * attention-zero rank (rank 2 of 3: two output groups) declares the same groups and stores. */
TEST(ds41_fp8_kv_cache_narrows_the_latent_and_index_groups_only) {
    for (int r : { 1, 2 })
    for (int world : { 1, 3 })
        for (int kv_dtype : { (int)RAD_DT_INVALID, (int)RAD_BF16, (int)RAD_F8E4M3 }) {
            Ds41Meta dm(r);
            const bool narrow = kv_dtype == RAD_F8E4M3;
            const int rank = world - 1;
            RadBuilder b;
            b.kv_block = r;
            ds41_encs(b);
            const RadBuildCtx build = ds41_ctx(kv_dtype, rank, world);
            int rc = RAD_OK;
            const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
            if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
            REQUIRE_EQ(rc, RAD_OK);
            std::map<std::string, const RecKV*> groups;
            for (const auto& g : b.kv_groups) groups[g.name] = &g;
            {
                const std::string cn = "kv_compressed_r" + std::to_string(r);
                const std::string in = "kv_index_r" + std::to_string(r);
                REQUIRE(groups.count(cn) && groups.count(in));
                const RecKV* cg = groups[cn];
                const RecKV* ig = groups[in];
                CHECK_EQ(cg->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(cg->d.head_dim, (narrow ? 544 : 512) / r / 2);
                CHECK_EQ(ig->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(ig->d.head_dim, (narrow ? 144 : 128) / r / 2);
            }
            REQUIRE(groups.count("kv_window"));
            CHECK_EQ(groups["kv_window"]->d.dtype, (uint32_t)RAD_BF16);
            if (r > 1) {           /* the compressor's ring of a ratio above 1 */
                REQUIRE(groups.count("kv_comp_tail_r2"));
                CHECK_EQ(groups["kv_comp_tail_r2"]->d.dtype, (uint32_t)RAD_F32);
            }
            int lat_st = 0, idx_st = 0, attn_c = 0, attn_w = 0, scores = 0, bad = 0;
            for (const auto& o : b.ops) {
                if (o.op == "entry_store") {
                    const long long n = pint(&o, "n");
                    const std::string want = !narrow ? "<absent>" : (n == 512 ? "e4m3_e4m3_16" : "e4m3_ue8m0_32");
                    lat_st += n == 512;
                    idx_st += n == 128;
                    if (pstr(&o, "format") != want) ++bad;
                } else if (o.op == "attn_sparse_sink") {
                    const bool comp = pint(&o, "ratio") > 0;
                    (comp ? attn_c : attn_w) += 1;
                    if (pstr(&o, "latent_format") != (narrow && comp ? "e4m3_e4m3_16" : "<absent>")) ++bad;
                } else if (o.op == "index_score") {
                    ++scores;
                    if (pstr(&o, "key_format") != (narrow ? "e4m3_ue8m0_32" : "<absent>")) ++bad;
                }
            }
            CHECK_EQ(bad, 0);
            CHECK_EQ(lat_st, 1);   /* one store a kv source (layer 1) */
            CHECK_EQ(idx_st, 1);
            if (rank == 0) {       /* an attention rank reads them: 2 compressing layers, 1 window-only,
                                    * the index source's runs of rows scored */
                CHECK_EQ(attn_c, 2);
                CHECK_EQ(attn_w, 1);
                CHECK(scores >= 1);
            }
            bool noted = false;
            for (const auto& n : b.notes) noted |= n.find("KV cache fp8") != std::string::npos;
            CHECK_EQ(noted, narrow);
        }
}

/* Text-only serving (max_enc_patches 0, which the engine sets when the container has no tower's
 * weights) declares no image-span router correction, even when the metadata states a
 * vision_config: such a container carries no exp_probs_b_vl, and its routers read the text bias. */
TEST(ds41_text_only_serving_declares_no_image_span_router_bias) {
    for (bool vision_cfg : { false, true }) {
        Ds41Meta dm(2, vision_cfg);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int text = 0, image = 0;
        for (const auto& w : b.weights) {
            const std::string& n = w.name;
            const auto ends = [&](const char* t) {
                const size_t m = std::strlen(t);
                return n.size() >= m && n.compare(n.size() - m, m, t) == 0;
            };
            text += ends(".glm_router.correction");
            image += ends(".glm_router.correction_vl");
        }
        CHECK(text > 0);
        CHECK_EQ(image, 0);
    }
}

/* The file stager reads a routed layer's file-tier experts by the layer's routing counts, copied
 * back at its first expert op from the buffer the last route report named. It takes them only from
 * a RAD_BUF_PERSIST buffer, whose address is the same in every pass (Ctx::route_counts_device), and
 * reads every layer whole otherwise: all of a rank's on-disk experts, every decode step. The trunk's
 * counts are declared persistent, at one rank and at three. */
TEST(ds41_routing_counts_are_persistent_so_the_file_stager_reads_only_what_routes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, world - 1, world);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int n = 0;
        for (const auto& buf : b.bufs) {
            const std::string& s = buf.name;
            const std::string tail = "expert_counts";
            if (s.size() < tail.size() || s.compare(s.size() - tail.size(), tail.size(), tail) != 0)
                continue;
            CHECK_EQ(buf.d.kind, (int)RAD_BUF_PERSIST);
            ++n;
        }
        CHECK(n >= 1);
    }
}

/* A router's f32 projection is held as bf16 and read by gemm_nt_f32's bf16-weight form only where
 * the core says every stored value of it is a bf16 value (rad_weight_bf16_exact). Here layer 0's
 * router is and layer 1's is not: layer 0 declares bf16 and passes w_dtype bf16 to its projection
 * (v2.11.0 SplitF32Proj runs bf16-weight routers locally on BF16 WMMA rather than column-splitting
 * with an f32 all_gather), while layer 1 keeps stock's f32 weight and ops (including the column
 * share at two and three ranks); with no router exact, nothing changes anywhere. The journal says
 * how many routers were held. */
TEST(ds41_a_router_goes_bf16_only_where_every_stored_value_is_a_bf16_value) {
    for (int world : { 1, 2, 3 })
        for (bool any : { false, true }) {
            Ds41Meta dm(2);
            MetaKV mk(dm.meta);
            /* Twelve experts split into column shares of whole 16-byte rows at three ranks only;
             * sixteen split at two. */
            if (world == 2) {
                mk.set("deepseek41.expert_count", "16");
                mk.m.n_expert = 16;
            }
            RadBuilder b;
            b.kv_block = 2;
            ds41_encs(b);
            if (any) b.bf16_exact = { "blk.0.glm_router.weight" };
            const RadBuildCtx build = ds41_ctx(RAD_BF16, world - 1, world);
            int rc = RAD_OK;
            const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
            if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
            REQUIRE_EQ(rc, RAD_OK);
            int w0 = 0, w1 = 0, op0 = 0, op1 = 0, bad = 0;
            for (const auto& w : b.weights) {
                const bool l0 = w.name == "blk.0.glm_router.weight";
                if (!l0 && w.name != "blk.1.glm_router.weight") continue;
                (l0 ? w0 : w1) += 1;
                if (w.d.dtype != (uint32_t)(l0 && any ? RAD_BF16 : RAD_F32)) ++bad;
            }
            for (const auto& o : b.ops) {
                if (o.op != "gemm_nt_f32" || o.w.size() != 1) continue;
                const std::string& n = b.weights[o.w[0] - 1].name;
                const bool l0 = n == "blk.0.glm_router.weight";
                if (!l0 && n != "blk.1.glm_router.weight") continue;
                (l0 ? op0 : op1) += 1;
                if (pstr(&o, "w_dtype") != (l0 && any ? "bf16" : "<absent>")) ++bad;
            }
            CHECK_EQ(w0, 1);
            CHECK_EQ(w1, 1);
            /* F32 routers also declare their column share at two and three ranks; BF16 routers
             * run locally on BF16 WMMA without SplitF32Proj. */
            CHECK_EQ(op0, (world == 1 || any) ? 1 : 2);
            CHECK_EQ(op1, world == 1 ? 1 : 2);
            CHECK_EQ(bad, 0);
            int said = 0;   /* Ds41Meta has three layers, each with its router. */
            for (const auto& note : b.notes)
                said += note == (any ? "routers held as bf16 (every stored value a bf16 value): 1 of 3"
                                     : "routers held as bf16 (every stored value a bf16 value): 0 of 3");
            CHECK_EQ(said, 1);
        }
}

/* Only bf16 and fp8 caches are served; the probe says fp8 is one. */
TEST(ds41_kv_cache_dtypes_other_than_bf16_and_fp8_are_refused) {
    Ds41Meta dm(2);
    for (int kv_dtype : { (int)RAD_I8, (int)RAD_F16 }) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(kv_dtype, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
        CHECK(err.find("--kv-cache-dtype") != std::string::npos);
    }
    RadArchProbe pb{};
    REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
    CHECK_EQ(pb.kv_fp8_ok, 1);
}

/* The engine's arena levels declare again at a smaller max_tok (RadBuildCtx::shape_probe): the
 * plugin offers it (probe), a sizing declare leaves the real declare's model in place (the step
 * reads it), names the same buffers with the same widths and no more rows, and keeps the
 * compressor's work rows (comp_stage, comp_page, comp_bpos and the compressed rows the step issues
 * at the real m.work) at their full height. */
TEST(ds41_sizing_declares_keep_the_real_model_and_the_work_rows) {
    {
        Ds41Meta dm(2);
        RadArchProbe pb{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.shape_probe_ok, 1);
    }
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        c.max_tok = 512;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        const int64_t work = real->work;
        CHECK_EQ(work, (int64_t)(512 + 2));
        for (int64_t R : { 64, 256 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            CHECK_EQ(real->work, work);
            CHECK_EQ(real->g.max_tok, (int64_t)512);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int smaller = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                CHECK_EQ(a.d.rank, b.d.rank);
                CHECK_EQ(a.d.kind, b.d.kind);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank > 0) {
                    CHECK(b.d.shape[0] <= a.d.shape[0]);
                    smaller += b.d.shape[0] < a.d.shape[0];
                }
                for (const char* w : { "comp_stage", "comp_page", "comp_bpos", "comp_pooled", "comp_latent",
                                       "comp_latent_normed", "index_k", "index_k_normed" })
                    if (a.name.find(w) != std::string::npos && a.name.size() - a.name.find(w) == std::strlen(w))
                        CHECK_EQ(b.d.shape[0], a.d.shape[0]);
            }
            CHECK(smaller > 0);
        }
        /* the step still runs on the real model after the sizing declares */
        auto k = kit(full, { 1, 1 }, { 30 });
        auto passes = run_passes(full, deepseek41::step, { k.get() }, rank, world);
        CHECK(steps_ok(passes));
    }
}

/* The core compares a sizing declare's ops with the real declare's: the same op at every index, and
 * the same fixed parameters (a capacity -- qsa_work's work -- may only be no larger). At a deep
 * context the indexer scores a step in several runs, one index_score op each; a smaller max_tok must
 * name the same runs. */
TEST(ds41_sizing_declares_name_the_real_graph_at_a_deep_context) {
    Ds41Meta dm(2);
    const int world = 1, rank = 0;
    RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
    c.max_tok = 1024;
    c.max_ctx = 524288;   /* 262145 compressed rows: 256-row index runs, four a 1024-token step */
    RadBuilder full;
    full.kv_block = 2;
    ds41_encs(full);
    REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
    CHECK(deepseek41::models[rank]->iparts > 1);
    for (int64_t R : { 256, 512 }) {
        RadBuildCtx q = c;
        q.max_tok = R;
        q.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
        CHECK_EQ(ops_differing(full, small, R), 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i) {
            for (uint32_t d = 1; d < full.bufs[i].d.rank; ++d)
                CHECK_EQ(small.bufs[i].d.shape[d], full.bufs[i].d.shape[d]);
            if (full.bufs[i].d.rank > 0) CHECK(small.bufs[i].d.shape[0] <= full.bufs[i].d.shape[0]);
        }
    }
}

TEST(ds41_split_index_preserves_run_ownership_and_gather_order) {
    for (int world : { 2, 3, 4, 6 }) for (int rank = 0; rank < world; ++rank) {
        Ds41Meta dm(1);
        dm.meta.n_expert = 24;
        for (size_t i = 0; i < dm.k.size(); ++i) {
            if (dm.k[i] == "deepseek41.attention.output_group_count") dm.vp[i] = "4";
            if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "24";
            if (dm.k[i] == "deepseek41.attention.indexer.top_k") dm.vp[i] = "512";
        }
        RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, world);
        c.max_tok = 8192;
        c.max_ctx = 262144;
        RadBuilder b;
        b.kv_block = 1;
        ds41_encs(b);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        const auto& L = m.layers[1];
        const int aw = (int)m.aw;
        REQUIRE(L.i_join && m.sel_part);
        REQUIRE_EQ(m.irows, 256);
        RadBuildCtx probe = c;
        probe.max_tok = 256;
        probe.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 1;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &probe), RAD_OK);
        CHECK_EQ(ops_differing(b, small, 256), 0);
        for (int t : { 1024, 2048, 2049, 4096, 8192 }) {
            auto k = kit(b, {}, { t });
            const auto steps = run_passes(b, deepseek41::step, { k.get() }, rank, world);
            REQUIRE(steps_ok(steps));
            const int passes = (t == 2048 || t == 4096 || t == 8192)
                                   ? (t + aw * 1024 - 1) / (aw * 1024)
                                   : 0;
            const int part = passes ? t / (aw * passes) : 0;
            int joins = 0, scores = 0, selected = 0;
            for (const auto& issue : steps[0]->issues) {
                if (issue.op == L.i_join) {
                    CHECK_EQ(issue.n, part * 512);
                    CHECK_EQ(issue.opd[1].offset, joins * part * aw * 512);
                    CHECK_EQ(issue.opd[1].rows, world * part);
                    if (rank < aw) CHECK_EQ(selected, (joins + 1) * part);
                    ++joins;
                }
                if (passes && rank < aw && issue.op == L.i_topk) {
                    CHECK_EQ(issue.opd.back().handle, m.sel_part);
                    CHECK_EQ(issue.opd.back().offset, (selected % part) * 512);
                    selected += (int)issue.n;
                }
                if (std::find(L.i_runs.begin(), L.i_runs.end(), issue.op) != L.i_runs.end()) {
                    if (passes) {
                        const int p = (joins * aw + rank) * (part / 256) + scores % (part / 256);
                        REQUIRE(p < (int)L.i_runs.size());
                        CHECK_EQ(issue.op, L.i_runs[(size_t)p]);
                    }
                    ++scores;
                }
            }
            CHECK_EQ(joins, passes);
            CHECK_EQ(scores, rank >= aw ? 0 : passes ? t / (256 * aw) : (t + 255) / 256);
        }
    }
}

TEST(ds41_packed_cache_rows_are_rank_independent) {
    struct Env {
        const char* key = "RADIANCE_DS41_PACK_KV";
        bool existed = std::getenv(key) != nullptr;
        std::string old = existed ? std::getenv(key) : "";
        ~Env() { if (existed) setenv(key, old.c_str(), 1); else unsetenv(key); }
    } env;
    setenv(env.key, "1", 1);
    std::map<int, int> full;
    for (const int world : { 1, 2, 4, 6 })
        for (int rank = 0; rank < world; ++rank) {
            Ds41Meta dm(2, false, true, 40, false, 3, 5);
            dm.meta.n_expert = 72;
            for (size_t i = 0; i < dm.k.size(); ++i)
                if (dm.k[i] == "deepseek41.expert_count") dm.vp[i] = "72";
            RadBuilder b;
            b.kv_block = 2;
            ds41_encs(b);
            auto c = ds41_ctx(RAD_F8E4M3, rank, world);
            c.max_spec = 5;
            REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
            std::map<std::string, const RecKV*> groups;
            for (const auto& g : b.kv_groups) groups[g.name] = &g;
            for (const char* key : { "kv_compressed_r2", "kv_index_r2", "kv_window", "kv_dspark" }) {
                REQUIRE(groups.count(key));
                CHECK_EQ(groups[key]->d.dtype, (uint32_t)RAD_F8E4M3);
            }
            CHECK_EQ(groups["kv_compressed_r2"]->d.head_dim, 288 / 2 / 2);
            CHECK_EQ(groups["kv_index_r2"]->d.head_dim, 80 / 2 / 2);
            CHECK_EQ(groups["kv_window"]->d.head_dim, 528 / 2);
            CHECK_EQ(groups["kv_dspark"]->d.head_dim, 528 / 2);
            int packed = 0;
            for (const auto& o : b.ops) {
                if (o.op == "attn_sparse_sink_packed") ++packed;
                CHECK(o.op != "attn_sparse_sink");
            }
            if (rank == 0) full[world] = packed;
            CHECK(packed == 0 || packed == full[world]);
            if (rank == 0) CHECK(packed >= 43);
        }
}

/* With 65537 compressed positions the real score plane holds 1023 rows. A
 * smaller step fits in one run, but must still declare the full op list. */
TEST(ds41_score_plane_follows_the_arena_level_up_to_one_run) {
    Ds41Meta dm(2);
    RadBuildCtx c = ds41_ctx(RAD_F8E4M3, 0, 1);
    c.max_tok = 4096;
    c.max_ctx = 131072;
    RadBuilder full;
    full.kv_block = 2;
    ds41_encs(full);
    REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
    const auto* real = deepseek41::models[0].get();
    REQUIRE(real && real->iparts > 1 && real->irows > 256);
    const RecBuf* plane = find_b(full, "index_score");
    REQUIRE(plane);
    CHECK_EQ(plane->d.shape[0], real->irows);
    for (int64_t rows : { 256, 1024 }) {
        RadBuildCtx q = c;
        q.max_tok = rows;
        q.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
        CHECK_EQ(ops_differing(full, small, rows), 0);
        const RecBuf* score = find_b(small, "index_score");
        REQUIRE(score);
        CHECK_EQ(score->d.shape[0], std::min(rows, real->irows));
        CHECK_EQ(score->d.shape[1], plane->d.shape[1]);
        CHECK(deepseek41::models[0].get() == real);
    }
}

/* With the DSpark drafter on, sizing declares are taken too. The query pass's planes (block rows a
 * drafting sequence, Q of them) keep the real height at every level the core asks for (none is
 * below max_seqs * (1 + depth) rows, so none is below Q); the context pass's planes follow the
 * step's rows like the trunk's; and the graph is the real one. */
TEST(ds41_sizing_declares_with_the_drafter_keep_its_query_planes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2, false, true);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        /* Q = 32 x 3 = 96 query rows. The levels are the ones the core asks for here: from
         * max_seqs * (1 + depth) = 128 rows rounded up to a power of two, at least 256, then x4
         * below max_tok (Engine::probe_arena_levels); a level below Q never comes. */
        c.max_tok = 2048;
        c.max_seqs = 32;
        c.max_spec = 3;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        REQUIRE(real->dsp.on);
        CHECK_EQ(real->dsp.Q, (int64_t)96);
        for (int64_t R : { 256, 1024 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            REQUIRE(deepseek41::probe_model != nullptr);
            CHECK(deepseek41::probe_model->dsp.on);
            CHECK_EQ(deepseek41::probe_model->dsp.Q, real->dsp.Q);
            CHECK_EQ(ops_differing(full, small, R), 0);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int query = 0, context = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank == 0 || a.name.find("dspark_") == std::string::npos) continue;
                bool ctx_rows = false;
                for (const char* w : { "dspark_src", "dspark_main", "dspark_main_normed", "dspark_ctx_kv",
                                       "dspark_ctx_kv_normed" })
                    ctx_rows = ctx_rows || (a.name.size() >= std::strlen(w) &&
                                            a.name.compare(a.name.size() - std::strlen(w), std::strlen(w), w) == 0);
                if (ctx_rows) {
                    CHECK_EQ(b.d.shape[0], (int64_t)R);
                    ++context;
                } else {
                    CHECK_EQ(b.d.shape[0], a.d.shape[0]);
                    ++query;
                }
            }
            CHECK(query > 0);
            CHECK(context > 0);
        }
    }
}

/* DSpark's context and query use different row ranges. Expand the device-only chains back to
 * their single ops and compare both passes with the separate-op trace, including every row
 * count. Exercise missing declarations (libref), resolution failures, and partial coverage. */
TEST(ds41_dspark_fuses_only_resolved_chains_and_preserves_all_rows) {
    const char* names[] = { "rmsnorm_rope_roundtrip", "rope_rows_roundtrip", "mhc_collapse_rmsnorm" };
    using Trace = std::vector<std::pair<std::string, int64_t>>;
    for (int world : { 1, 3, 6 }) {
        for (int rank = 0; rank < world; ++rank) {
            Trace stock[2];
            const int stages = world == 6 ? 3 : 1, block = world == 6 ? 5 : 3;
            for (int mask : { 0, 1, 2, 4, 7, 8 }) {
                Ds41Meta dm(2, false, true, 3, false, stages, block);
                RadBuilder b;
                b.kv_block = 2;
                ds41_encs(b);
                for (int i = 0; i < 3; ++i) {
                    if (mask == 8) b.refuse.insert(names[i]);
                    else if (!(mask & (1 << i))) b.undeclared.insert(names[i]);
                }
                auto c = ds41_ctx(RAD_BF16, rank, world);
                c.max_spec = block;
                REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
                const auto& m = *deepseek41::models[rank];
                REQUIRE(m.dsp.on);
                const auto trunk = kit(b, {}, { 12, 8 }, 0);
                const auto context = context_pass(b, *trunk);
                const auto query = query_pass(b, 2, block, block);
                const auto passes = run_passes(b, deepseek41::step, { context.get(), query.get() }, rank, world);
                REQUIRE(steps_ok(passes));
                for (int pass : { 0, 1 }) {
                    Trace expanded;
                    int fused[3]{};
                    for (const auto& issue : passes[pass]->issues) {
                        const RecOp* op = b.op_of(issue.op);
                        REQUIRE(op && op->resolved);
                        const auto emit = [&](const char* name) { expanded.emplace_back(name, issue.n); };
                        if (op->op == names[0] || op->op == names[1]) {
                            const bool key = op->op == names[0];
                            ++fused[key ? 0 : 1];
                            CHECK_EQ(issue.n, pass ? 2 * block : 20);
                            REQUIRE(param(op, "M") != nullptr);
                            CHECK_EQ(param(op, "M")->ihi, pass ? m.dsp.Q : c.max_tok);
                            CHECK_EQ(pint(op, "inverse"), key ? 0 : 1);
                            REQUIRE_EQ(issue.opd.size(), key ? (size_t)5 : (size_t)3);
                            const auto& d = m.dsp;
                            CHECK_EQ(issue.opd[0].handle, !key ? d.o : pass ? d.kv_ : d.ckv);
                            if (key) CHECK_EQ(issue.opd[2].handle, pass ? d.kvn : d.ckvn);
                            CHECK(issue.opd.back().raw == passes[pass]->batch->positions);
                            CHECK_EQ(pint(op, "block"), 32);
                            CHECK(pstr(op, "format") == "fp8_e4m3");
                            CHECK(pstr(op, "scale") == "ue8m0");
                            if (key) emit("rmsnorm");
                            emit("ds41_rope_rows");
                            emit("quant_roundtrip");
                        } else if (op->op == names[2]) {
                            ++fused[2];
                            CHECK_EQ(issue.n, 2 * block);
                            REQUIRE_EQ(issue.opd.size(), (size_t)5);
                            const auto& d = m.dsp;
                            const bool ffn = issue.opd[4].handle == d.act.x;
                            CHECK_EQ(issue.opd[0].handle, ffn ? d.h1 : d.h0);
                            CHECK_EQ(issue.opd[1].handle, ffn ? d.pre_a : d.pre_f);
                            CHECK_EQ(issue.opd[2].handle, d.x);
                            emit("mhc_collapse");
                            emit("rmsnorm");
                        } else {
                            emit(op->op.c_str());
                        }
                    }
                    CHECK_EQ(fused[0], !m.zero && (mask & 1) ? stages : 0);
                    CHECK_EQ(fused[1], pass && !m.zero && (mask & 2) ? stages : 0);
                    /* Merged DS41 DSpark uses mhc_post_collapse_rmsnorm for stages past 0 and the final
                         * collapse; the stage-0 mhc_collapse_rmsnorm is the only op of this name. */
                    CHECK_EQ(fused[2], pass && (mask & 4) && !m.zero ? 1 : 0);
                    if (mask == 0) stock[pass] = expanded;
                    else CHECK(expanded == stock[pass]);
                }
            }
        }
    }
}

RAD_TEST_MAIN()

/* ==================================================================== opt-in decode switches */
namespace {

/* A declare of the 4-layer model (kv and index source at layer 1) on `rank` of `world`, and a decode
 * and a prefill step over it. */
struct StepRun {
    RadBuilder b;
    int rc = RAD_OK;
    std::unique_ptr<Kit> dec, pre;
    std::vector<std::unique_ptr<RadCtx>> steps;
    StepRun(int rank, int world, int64_t max_tok = 64, bool quant_q = false, bool engram = false) {
        Ds41Meta dm(2, false, false, 4, engram);
        MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
        if (world == 4) { mk.set("deepseek41.expert_count", "16"); mk.m.n_expert = 16; }
        b.kv_block = 2;
        ds41_encs(b);
        if (quant_q) {
            RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
            b.encs.push_back({ "attn_q_a.weight", i8h });
            b.encs.push_back({ "attn_kv.weight", i8h });
        }
        RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        build.max_tok = max_tok;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return; }
        dec = kit(b, { 1, 1 }, {});
        pre = kit(b, {}, { 8 }, 0);
        steps = run_passes(b, deepseek41::step, { dec.get(), pre.get() }, rank, world);
    }
    uint64_t hash() const { return graph_hash(b) ^ issue_hash(b, steps, { dec.get(), pre.get() }); }
    /* The step lint's findings with every number dropped: the stock step already has some under
     * the recording builder, so a switch is held to adding no new kind. */
    std::set<std::string> lint() const {
        std::set<std::string> out;
        for (std::string f : lint_step(b, view(steps))) {
            f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
            out.insert(f);
        }
        return out;
    }
};
/* Findings in `got` that `stock` does not have, printed; their count. */
size_t new_lint(const std::set<std::string>& got, const std::set<std::string>& stock) {
    size_t n = 0;
    for (const auto& f : got)
        if (!stock.count(f) && ++n <= 12) std::fprintf(stderr, "    new lint: %s\n", f.c_str());
    return n;
}

}  // namespace

/* The fused all-reduce + post + collapse at three ranks, against the separate all-reduce (ar_pcn3
 * cleared): every world but three declares and issues the same program either way, and four ranks
 * fuse either way. On three ranks the fused op is declared on the layers a four-rank declare has it on, on every
 * rank (a collective: the attention-zero rank launches it too); the layer before each hands it its
 * MoE all-reduce on every step inside the fused row cap, so such a step issues one launch a fused
 * layer fewer (two on the attention-zero rank, whose post and collapse it also is), and a wider
 * prefill issues the stock ops. Every layer's attention all-reduce goes the same way into the
 * ffn side's post + collapse + norm, on every rank: one more launch a layer fewer. */
/* Two output groups leave the third rank without any attention heads.
 * Neither its trunk nor its block drafter reads rotary positions. */
TEST(ds41_attention_zero_omits_rotary_tables) {
    for (int rank : { 0, 2 }) {
        Ds41Meta dm(2, false, true);
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, 3);
        c.max_spec = 3;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
        const bool attention = rank == 0;
        CHECK_EQ(find_b(b, "rope_window") != nullptr, attention);
        CHECK_EQ(find_b(b, "rope_compressed") != nullptr, attention);
        auto trunk = kit(b, {}, { 8 }, 0);
        auto ctx = context_pass(b, *trunk);
        auto query = query_pass(b, 1, 3, 3);
        auto passes = run_passes(b, deepseek41::step, { trunk.get(), ctx.get(), query.get() }, rank, 3);
        REQUIRE(steps_ok(passes));
        REQUIRE_EQ(passes.size(), (size_t)3);
        for (const auto& pass : passes)
            CHECK_EQ(issue_of(b, *pass, "rope_table") != nullptr, attention);
    }
}

/* MoeQ hands its all-reduce to ar_pcn_a / ar_pcn_fin only while T <= ar_out_rows (min(max_tok,
 * kArPcnMaxRows = 96)); otherwise it issues its own all_reduce. Here max_tok=64 keeps every tested T
 * inside the fused form on layers 0..2 while the last layer handoff to ar_pcn_fin exists on TP4
 * and not on TP3. Verified on TP4 (exact and lossy) and TP3 (exact). */
TEST(ds41_moe_ar_out_rows_overrides_ar_wide_write_rows) {
    const std::string fused = "ar_mhc_post_collapse_rmsnorm";
    struct Case { int world; int wire_lossy; };
    for (const Case& tc : std::vector<Case>{ { 4, 0 }, { 4, 1 }, { 3, 0 } }) {
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);
        mk.set("deepseek41.expert_count", "24");   /* divisible by 2*world for both TP3 and TP4 */
        mk.m.n_expert = 24;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        RadBuildCtx build = ds41_ctx(RAD_BF16, 0, tc.world);
        build.max_tok = 64;
        build.max_seqs = 8;
        build.max_spec = 5;            /* ar_wide_write_rows = 8 * 6 = 48 */
        build.tp_wire_lossy = tc.wire_lossy;
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        const auto& m = *deepseek41::models[0];
        REQUIRE(rad::arch::ar_wide_write_rows(m.g) == 48);
        int n_fused_a = 0, n_fused_f = 0;
        for (int l = 0; l < 4; ++l) {
            n_fused_a += m.layers[(size_t)l].ar_pcn_a != 0;
            n_fused_f += m.layers[(size_t)l].ar_pcn_f != 0;
        }
        REQUIRE_EQ(n_fused_a, 3);      /* layers 1..3 fuse the previous layer's MoE all_reduce */
        for (int T : { 32, 40, 56 }) {
            const bool inside = T <= m.layers[0].moe.ar_out_rows;
            for (int l = 0; l < 3; ++l)
                CHECK_EQ(m.layers[(size_t)l].moe.issues_ar(T, T), !inside);
            /* On TP4 the last layer hands its sum to m.ar_pcn_fin inside its row cap; on TP3 it has no next fused form. */
            CHECK_EQ(m.layers[3].moe.issues_ar(T, T), !(inside && m.ar_pcn_fin != 0));
            auto k = kit(b, {}, { T }, 0);
            const auto ws = run_passes(b, deepseek41::step, { k.get() }, 0, tc.world);
            CHECK(steps_ok(ws));
            const auto ops = issued_ops(b, *ws[0]);
            /* Embedding + 4 layers * (attention + MoE) = 9 collectives total: fused or all_reduce. */
            const int want_fused = inside ? (n_fused_a + n_fused_f + (m.ar_pcn_fin != 0)) : 0;
            CHECK_EQ(count_issued(ops, fused), want_fused);
            CHECK_EQ(count_issued(ops, "all_reduce"), 9 - want_fused);
        }
    }
}

TEST(ds41_ar_pcn3_fuses_at_three_ranks_where_tp4_does) {
    struct Pcn3 {
        explicit Pcn3(bool on) { deepseek41::ar_pcn3 = on; }
        ~Pcn3() { deepseek41::ar_pcn3 = true; }
    };
    const std::string fused = "ar_mhc_post_collapse_rmsnorm", plain = "mhc_post_collapse_rmsnorm";

    /* four ranks: where the fused op is declared, and that the three-rank choice changes nothing there */
    bool tp4[4] = {};
    uint64_t hash4[2] = {};
    for (int on = 0; on < 2; ++on) {
        Pcn3 p(on != 0);
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
        mk.set("deepseek41.expert_count", "16");
        mk.m.n_expert = 16;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 4);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        hash4[on] = graph_hash(b);
        const auto& m = *deepseek41::models[0];
        for (int l = 0; l < 4; ++l) {
            tp4[l] = m.layers[(size_t)l].ar_pcn_a != 0;
            /* Wave 4 declares the MoE hand-off's row cap on four ranks too (was 0 there):
             * the next layer's fused op takes it, capped at min(max_tok 64, 96). */
            const bool hands4 = l + 1 < 4 ? m.layers[(size_t)(l + 1)].ar_pcn_a != 0
                                         : m.ar_pcn_fin != 0;
            CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows, (int64_t)(hands4 ? 64 : 0));
        }
    }
    CHECK_EQ(hash4[0], hash4[1]);
    CHECK(!tp4[0] && tp4[1] && tp4[2] && tp4[3]);

    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            std::vector<std::string> stock_dec, stock_wide;
            int stock_ar = 0;
            {
                Pcn3 p(false);
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_ar = count_issued(stock_dec, "all_reduce");
                CHECK_EQ(count_op(s.b, fused), 0);
                auto wide = kit(s.b, {}, { 128 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            StepRun s(rank, world, 256);   /* as declared outside tests: fused at three ranks */
            REQUIRE_EQ(s.rc, RAD_OK);
            CHECK(steps_ok(s.steps));
            if (world != 3) { CHECK_EQ(s.hash(), stock); continue; }
            CHECK(s.hash() != stock);
            const auto& m = *deepseek41::models[rank];
            int n_fused = 0, n_f = 0;
            for (int l = 0; l < 4; ++l) {
                const bool has = m.layers[(size_t)l].ar_pcn_a != 0;
                CHECK_EQ(has, tp4[l]);
                n_fused += has;
                CHECK(m.layers[(size_t)l].ar_pcn_f != 0);
                n_f += m.layers[(size_t)l].ar_pcn_f != 0;
                const bool hands = l + 1 < 4 && tp4[l + 1];
                CHECK_EQ(m.layers[(size_t)l].moe.ar_out, hands);
                CHECK_EQ(m.layers[(size_t)l].moe.ar_out_rows,
                         (int64_t)(hands ? deepseek41::kArPcnMaxRows : 0));
            }
            /* the decode step and the 8-row prefill: inside the cap */
            for (const auto& c : s.steps) {
                const auto got = issued_ops(s.b, *c);
                CHECK_EQ(count_issued(got, fused), n_fused + n_f);
                if (c == s.steps[0]) {
                    CHECK_EQ(count_issued(got, "all_reduce"), stock_ar - n_fused - n_f);
                    /* pcn_a's plain form goes with ar_pcn_a (the attention-zero rank has none:
                     * its post and collapse go), pcn_f's with ar_pcn_f on every rank */
                    CHECK_EQ(count_issued(got, plain),
                             count_issued(stock_dec, plain) - (m.zero ? 0 : n_fused) - n_f);
                    for (const char* gone : { "mhc_post", "mhc_collapse" })
                        CHECK_EQ(count_issued(got, gone),
                                 count_issued(stock_dec, gone) - (m.zero ? n_fused : 0));
                    const size_t extra_pf =
                        (size_t)(count_issued(got, "prefetch") - count_issued(stock_dec, "prefetch"));
                    CHECK_EQ(got.size(),
                             stock_dec.size() + extra_pf - (size_t)(m.zero ? 2 : 1) * n_fused - (size_t)n_f);
                }
            }
            /* 128 rows: past the cap, so the MoE block reduces and the plain op runs, as stock */
            auto wide = kit(s.b, {}, { 128 }, 0);
            const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
            CHECK(steps_ok(ws));
            CHECK(issued_ops(s.b, *ws[0]) == stock_wide);
        }
    }
}

/* Over several ranks a one-token step row-shards each Engram projection (Model::e_cols): a rank
 * keeps the replicated weight and also declares its block of the (hc + 1) * D = 1280 output rows,
 * the blocks tile the width in rank order, and at one token the rank's GEMM writes its block before
 * one all_gather lays the blocks out as engram_kv's row: one op more than the replicated
 * projection (deepseek41::engram_split cleared). Wider steps, decode and prefill, issue the
 * replicated projection's ops, and no new kind of lint finding appears. Three ranks do not split
 * 1280 into whole 16-byte words: blocks of 432 (16s), the last rank's GEMM 416 columns of its
 * block, 16 columns nothing reads at the end of the row. One rank declares and issues the
 * replicated program. */
TEST(ds41_engram_projection_is_row_sharded_at_one_token_steps) {
    struct Split {
        explicit Split(bool on) { deepseek41::engram_split = on; }
        ~Split() { deepseek41::engram_split = true; }
    };
    /* StepRun's steps (two decode rows, an 8-row prefill), then a one-token step. */
    struct Run {
        StepRun s;
        std::unique_ptr<Kit> one;
        uint64_t hash = 0;
        Run(int rank, int world) : s(rank, world, 64, false, true) {
            if (s.rc != RAD_OK) return;
            hash = s.hash();
            one = kit(s.b, { 1 }, {});
            for (auto& c : run_passes(s.b, deepseek41::step, { one.get() }, rank, world))
                s.steps.push_back(std::move(c));
        }
    };
    const int64_t E = 1280;
    for (int world : { 1, 2, 3 }) {
        int64_t next = 0;
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            int stock_gath = 0;
            std::set<std::string> stock_lint;
            std::vector<std::vector<std::string>> stock_ops;
            {
                Split off(false);
                Run r(rank, world);
                REQUIRE_EQ(r.s.rc, RAD_OK);
                CHECK(steps_ok(r.s.steps));
                CHECK_EQ(deepseek41::models[rank]->e_cols, (int64_t)0);
                stock = r.hash;
                stock_gath = count_op(r.s.b, "all_gather");
                stock_lint = r.s.lint();
                for (const auto& c : r.s.steps) stock_ops.push_back(issued_ops(r.s.b, *c));
            }
            Run r(rank, world);
            REQUIRE_EQ(r.s.rc, RAD_OK);
            CHECK(steps_ok(r.s.steps));
            const auto& m = *deepseek41::models[rank];
            const RecWeight* full = find_w(r.s.b, "blk.1.engram_kv.weight");
            REQUIRE(full != nullptr);
            CHECK_EQ(full->d.shape[0], E);
            CHECK_EQ(full->d.shard, (int)RAD_SHARD_NONE);
            const RecWeight* w = find_w(r.s.b, "blk.1.engram_kv_rows.weight");
            if (world == 1) {
                CHECK_EQ(m.e_cols, (int64_t)0);
                CHECK(w == nullptr);
                CHECK_EQ(r.hash, stock);
                continue;
            }
            const int64_t cols = world == 3 ? 432 : E / world;
            CHECK_EQ(m.e_cols, cols);
            CHECK_EQ(m.e_n, std::min(cols, E - rank * cols));
            REQUIRE(w != nullptr);
            CHECK(w->d.source && std::string(w->d.source) == "blk.1.engram_kv.weight");
            CHECK(find_map(r.s.b, "blk.1.engram_kv_rows.weight") == nullptr);
            CHECK_EQ(w->d.shard, (int)RAD_SHARD_ROW);
            CHECK_EQ(w->d.shape[0], m.e_n);
            if (w->span_set) {
                CHECK_EQ(w->span_lo, rank * cols);
                CHECK_EQ(w->span_hi, rank * cols + m.e_n);
            }
            CHECK_EQ(rank * cols, next);
            next += m.e_n;
            const RecBuf* kv = find_b(r.s.b, "engram_kv");
            REQUIRE(kv != nullptr);
            CHECK_EQ(kv->d.shape[1], world * cols);
            CHECK_EQ(count_op(r.s.b, "all_gather"), stock_gath + 1);
            REQUIRE_EQ(r.s.steps.size(), stock_ops.size());
            for (size_t i = 0; i < r.s.steps.size(); ++i) {
                const auto got = issued_ops(r.s.b, *r.s.steps[i]);
                const int more = i + 1 == r.s.steps.size() ? 1 : 0;
                CHECK_EQ(count_issued(got, "all_gather"), count_issued(stock_ops[i], "all_gather") + more);
                CHECK_EQ(got.size(), stock_ops[i].size() + (size_t)more);
            }
            CHECK_EQ(new_lint(r.s.lint(), stock_lint), (size_t)0);
        }
        if (world > 1) CHECK_EQ(next, E);
    }
}

/* RADIANCE_DS41_STEP_TRIM is a bit a trim, each off by default: unset or 0, every rank of one and
 * of three declares and issues the stock program. Bit 4 fills the shared arm's ones plane once a
 * step, so a step issues a fill a layer fewer and one more. Bit 2 declares the routing table, a
 * persistent [layers, experts] i32 buffer the routers write by row, and issues what stock does.
 * Bit 1 issues stock's ops in another order: each layer's ffn mix (and the shared gate_up ahead
 * of it) before the router's selection, on a step inside the row bound; a wider prefill keeps
 * stock's order. No bit adds a kind of lint finding, alone or together. All seven bits are the
 * default; RADIANCE_DS41_STEP_TRIM=0 selects the stock program. */
TEST(ds41_step_trim_defaults_to_all_bits_and_each_changes_only_its_own_ops) {
    struct TrimEnv {
        explicit TrimEnv(const char* v) {
            if (v) setenv("RADIANCE_DS41_STEP_TRIM", v, 1);
            else unsetenv("RADIANCE_DS41_STEP_TRIM");
        }
        ~TrimEnv() { unsetenv("RADIANCE_DS41_STEP_TRIM"); }
    };
    const std::string select = "router_scored_topk", mix = "mhc_mix";
    const auto no_fill = [](std::vector<std::string> v) {
        v.erase(std::remove(v.begin(), v.end(), std::string("fill")), v.end());
        return v;
    };
    /* what is issued right before each selection */
    const auto before_select = [&](const std::vector<std::string>& v) {
        std::vector<std::string> out;
        for (size_t i = 1; i < v.size(); ++i)
            if (v[i] == select) out.push_back(v[i - 1]);
        return out;
    };
    for (int world : { 1, 3 }) {
        for (int rank = 0; rank < world; ++rank) {
            uint64_t stock = 0;
            size_t stock_routed = 0;
            std::vector<std::string> stock_dec, stock_wide;
            std::set<std::string> stock_lint;
            {
                TrimEnv env("0");
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                stock = s.hash();
                stock_lint = s.lint();
                stock_dec = issued_ops(s.b, *s.steps[0]);
                stock_routed = s.steps[0]->routed_layers.size();
                CHECK_EQ(stock_routed, (size_t)4);
                CHECK_EQ(s.b.route_table, (rad_buf)0);
                CHECK_EQ(count_issued(before_select(stock_dec), mix), 0);
                auto wide = kit(s.b, {}, { 128 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                stock_wide = issued_ops(s.b, *ws[0]);
            }
            uint64_t default_trim = 0;
            {
                TrimEnv env(nullptr);
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK(steps_ok(s.steps));
                default_trim = s.hash();
                CHECK(default_trim != stock);
                const auto& m = *deepseek41::models[rank];
                CHECK_EQ(m.trim, 7);
                CHECK(m.shared_one != 0);
                CHECK(s.b.route_table != 0);
            }
            {
                TrimEnv env("0");
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK_EQ(s.hash(), stock);
            }
            for (int bits : { 1, 2, 4, 7 }) {
                TrimEnv env(std::to_string(bits).c_str());
                StepRun s(rank, world, 256);
                REQUIRE_EQ(s.rc, RAD_OK);
                CHECK(steps_ok(s.steps));
                CHECK(s.hash() != stock);
                if (bits == 7) CHECK_EQ(s.hash(), default_trim);
                CHECK_EQ(new_lint(s.lint(), stock_lint), (size_t)0);
                const auto& m = *deepseek41::models[rank];
                REQUIRE(m.g.n_ff > 0);   /* every rank of this model holds shared width */
                const auto got = issued_ops(s.b, *s.steps[0]);
                auto wide = kit(s.b, {}, { 128 }, 0);
                const auto ws = run_passes(s.b, deepseek41::step, { wide.get() }, rank, world);
                CHECK(steps_ok(ws));
                const auto got_wide = issued_ops(s.b, *ws[0]);

                /* bit 4: four layers' fills become one */
                const int fewer = (bits & 4) ? 4 - 1 : 0;
                CHECK_EQ((m.shared_one != 0), (bits & 4) != 0);
                CHECK_EQ(count_issued(got, "fill"), count_issued(stock_dec, "fill") - fewer);
                CHECK_EQ(got.size(), stock_dec.size() - (size_t)fewer);
                CHECK_EQ(got_wide.size(), stock_wide.size() - (size_t)fewer);

                /* bit 2: the table, and every layer still reports */
                CHECK_EQ(s.b.route_table != 0, (bits & 2) != 0);
                CHECK_EQ(m.mw.ecnt_pitch, (int64_t)((bits & 2) ? 12 : 0));
                if (bits & 2) {
                    CHECK_EQ(s.b.route_table, m.mw.ecnt);
                    const RadBufDecl& d = s.b.bufs[s.b.route_table - 1].d;
                    CHECK_EQ((int)d.kind, (int)RAD_BUF_PERSIST);
                    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
                    CHECK_EQ(d.rank, (uint32_t)2);
                    CHECK_EQ(d.shape[0], (int64_t)4);
                    CHECK_EQ(d.shape[1], (int64_t)12);
                }
                CHECK_EQ(s.steps[0]->routed_layers.size(), stock_routed);

                /* bit 1: stock's ops, the mix ahead of each selection; not on the wide step */
                CHECK(no_fill(got_wide) == no_fill(stock_wide));
                for (int l = 0; l < 4; ++l)
                    CHECK_EQ(m.layers[(size_t)l].moe.sh_router_rows,
                             (int64_t)((bits & 1) ? deepseek41::kArPcnMaxRows : 0));
                if (!(bits & 1)) {
                    CHECK(no_fill(got) == no_fill(stock_dec));
                } else {
                    auto a = no_fill(got), e = no_fill(stock_dec);
                    CHECK(a != e);
                    std::sort(a.begin(), a.end());
                    std::sort(e.begin(), e.end());
                    CHECK(a == e);
                    const auto prev = before_select(got);
                    CHECK_EQ(prev.size(), (size_t)4);
                    CHECK_EQ(count_issued(prev, mix), 4);
                }
            }
        }
    }
}

/* The seven settings our TP4 speed gates ran with are the plugin defaults after this change:
 * RADIANCE_DS41_STEP_TRIM=7, AR_PCN4=1, DEDUP_Q=1, QKV_MULTI=1, COUPLE_QTEMP=0.95 and DSPARK_CAND=32
 * turn on with nothing in the environment; RADIANCE_DS41_CHAIN stays opt-in. Every variable still
 * wins when set, and each of the six defaults has an explicit off value. */
namespace {

/* Isolate the speed and CED settings, restoring the environment after each case. */
struct SpeedEnv {
    struct Saved {
        const char* name;
        std::string val;
        bool set;
    };
    std::vector<Saved> saved;
    SpeedEnv() {
        for (const char* n : { "RADIANCE_DS41_CHAIN", "RADIANCE_DS41_STEP_TRIM",
                               "RADIANCE_DS41_AR_PCN4", "RADIANCE_DS41_DEDUP_Q",
                               "RADIANCE_DS41_QKV_MULTI", "RADIANCE_DS41_COUPLE_QTEMP",
                               "RADIANCE_DS41_DSPARK_CAND", "RADIANCE_DS41_FUSE_CONN",
                               "RADIANCE_DS41_ENGRAM_GATHER_AHEAD", "RADIANCE_DS41_SPLIT_INDEX",
                               "RADIANCE_DS41_CED_MODE", "RADIANCE_DS41_CED_SKIP",
                               "RADIANCE_DS41_CED_COMPACT", "RADIANCE_DS41_CED_REPLAY",
                               "RADIANCE_DS41_TRACE", "RADIANCE_ENGRAM_STATS" }) {
            const char* v = std::getenv(n);
            saved.push_back({ n, v ? v : "", v != nullptr });
            unsetenv(n);
        }
    }
    void set(const char* n, const char* v) { setenv(n, v, 1); }
    ~SpeedEnv() {
        for (const auto& s : saved) {
            if (s.set) setenv(s.name, s.val.c_str(), 1);
            else unsetenv(s.name);
        }
    }
};

struct SpeedDecl {
    int rc = RAD_OK;
    bool ar_pcn4 = false, dedup_q = false, qkv_multi = false, fuse_conn = false, gather_ahead = false;
    bool split_index = false;
    int trim = -1, dsp_cand = -1, dsp_dcand = -1;
    double couple_qtemp = 0.0, op_qtemp = 0.0;
    bool has_couple = false;
    std::vector<std::string> notes;
    uint64_t graph = 0;
};

/* A declare with the drafter and coupled proposal on, so all seven settings are exercised. */
SpeedDecl declare_speed(int rank, int world) {
    Ds41Meta dm(2, false, true, 3);
    MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
    if (world == 4) { mk.set("deepseek41.expert_count", "16"); mk.m.n_expert = 16; }
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
    c.max_spec = 3;
    c.draft_coupling = 1;
    SpeedDecl r;
    r.rc = deepseek41::declare(&b, mk.meta(), &c);
    if (r.rc != RAD_OK) return r;
    const auto& m = *deepseek41::models[rank];
    r.ar_pcn4 = m.ar_pcn4;
    r.dedup_q = m.dedup_q;
    r.qkv_multi = m.qkv_multi;
    r.fuse_conn = m.fuse_conn;
    r.gather_ahead = m.gather_ahead;
    r.split_index = m.split_index;
    r.trim = m.trim;
    r.dsp_cand = m.dsp_cand;
    r.dsp_dcand = (int)m.dsp.cand;
    r.couple_qtemp = m.couple_qtemp;
    for (const auto& o : b.ops)
        if (o.op == "dflash_couple_propose") {
            r.has_couple = true;
            r.op_qtemp = pflt(&o, "q_temp");
        }
    r.notes = b.notes;
    r.graph = graph_hash(b);
    return r;
}

bool note_has(const SpeedDecl& r, const std::string& text) {
    for (const auto& n : r.notes)
        if (n.find(text) != std::string::npos) return true;
    return false;
}

int notes_matching(const SpeedDecl& r, const std::string& text) {
    int n = 0;
    for (const auto& s : r.notes)
        if (s.find(text) != std::string::npos) ++n;
    return n;
}

}  // namespace

TEST(ds41_tested_speed_settings_are_defaults_at_tp1_tp2_tp4) {
    for (int world : { 1, 2, 4 }) {
        for (int rank = 0; rank < world; ++rank) {
            SpeedEnv env;
            const SpeedDecl r = declare_speed(rank, world);
            REQUIRE_EQ(r.rc, RAD_OK);
            CHECK(r.ar_pcn4);
            CHECK(r.dedup_q);
            CHECK(r.qkv_multi);
            CHECK(r.fuse_conn);
            CHECK(r.gather_ahead);
            CHECK(r.split_index);
            CHECK_EQ(r.trim, 7);
            CHECK_EQ(r.dsp_cand, 32);
            CHECK_EQ(r.dsp_dcand, 32);
            CHECK(std::fabs(r.couple_qtemp - 0.95) < 1e-12);
            REQUIRE(r.has_couple);
            CHECK(std::fabs(r.op_qtemp - 0.95) < 1e-12);
            CHECK_EQ(notes_matching(r, "DS41 speed settings:"), 1);
            CHECK(note_has(r, "DS41 speed settings: chain off"));
            CHECK(note_has(r, "step_trim 7"));
            CHECK(note_has(r, "ar_pcn4 on"));
            CHECK(note_has(r, "dedup_q on"));
            CHECK(note_has(r, "qkv_multi on"));
            CHECK(note_has(r, "couple_qtemp 0.95"));
            CHECK(note_has(r, "dspark_cand 32"));
            CHECK(note_has(r, "fuse_conn on"));
            CHECK(note_has(r, "gather_ahead on"));
            CHECK(note_has(r, "split_index on"));
            CHECK(note_has(r, "ced_mode stock"));
        }
        {
            SpeedEnv env;
            const SpeedDecl base = declare_speed(0, world);
            REQUIRE_EQ(base.rc, RAD_OK);
            env.set("RADIANCE_DS41_CHAIN", "1");
            env.set("RADIANCE_DS41_STEP_TRIM", "7");
            env.set("RADIANCE_DS41_AR_PCN4", "1");
            env.set("RADIANCE_DS41_DEDUP_Q", "1");
            env.set("RADIANCE_DS41_QKV_MULTI", "1");
            env.set("RADIANCE_DS41_COUPLE_QTEMP", "0.95");
            env.set("RADIANCE_DS41_DSPARK_CAND", "32");
            env.set("RADIANCE_DS41_FUSE_CONN", "1");
            env.set("RADIANCE_DS41_ENGRAM_GATHER_AHEAD", "1");
            env.set("RADIANCE_DS41_SPLIT_INDEX", "1");
            env.set("RADIANCE_DS41_CED_MODE", "stock");
            const SpeedDecl r = declare_speed(0, world);
            REQUIRE_EQ(r.rc, RAD_OK);
            CHECK_EQ(r.graph, base.graph);
            CHECK_EQ(r.ar_pcn4, base.ar_pcn4);
            CHECK_EQ(r.dedup_q, base.dedup_q);
            CHECK_EQ(r.qkv_multi, base.qkv_multi);
            CHECK_EQ(r.fuse_conn, base.fuse_conn);
            CHECK_EQ(r.gather_ahead, base.gather_ahead);
            CHECK_EQ(r.split_index, base.split_index);
            CHECK_EQ(r.trim, base.trim);
            CHECK_EQ(r.dsp_cand, base.dsp_cand);
            CHECK_EQ(r.dsp_dcand, base.dsp_dcand);
            CHECK_EQ(r.couple_qtemp, base.couple_qtemp);
            CHECK_EQ(r.op_qtemp, base.op_qtemp);
            CHECK(note_has(r, "DS41 speed settings: chain on"));
        }
    }
    /* Since 2.10.0 the probe asks for chaining always (upstream's form). RADIANCE_DS41_CHAIN=1 now
     * only opts in the rows deepseek41 shares with other plugins (r4d_rows.cpp kChainedDs41Shared). */
    {
        SpeedEnv env;
        Ds41Meta dm(2);
        RadArchProbe pb{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.chain_pays, RAD_CHAIN_ALWAYS);
        env.set("RADIANCE_DS41_CHAIN", "0");
        pb = RadArchProbe{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.chain_pays, RAD_CHAIN_ALWAYS);
        env.set("RADIANCE_DS41_CHAIN", "1");
        pb = RadArchProbe{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.chain_pays, RAD_CHAIN_ALWAYS);
    }
}

TEST(ds41_each_speed_setting_has_a_working_off_switch) {
    struct Off {
        const char* env;
        const char* val;
        const char* note;
    };
    const Off offs[] = {
        { "RADIANCE_DS41_AR_PCN4", "0", "ar_pcn4 off" },
        { "RADIANCE_DS41_DEDUP_Q", "0", "dedup_q off" },
        { "RADIANCE_DS41_QKV_MULTI", "0", "qkv_multi off" },
        { "RADIANCE_DS41_STEP_TRIM", "0", "step_trim 0" },
        { "RADIANCE_DS41_COUPLE_QTEMP", "0.6", "couple_qtemp 0.6" },
        { "RADIANCE_DS41_DSPARK_CAND", "16", "dspark_cand 16" },
        { "RADIANCE_DS41_FUSE_CONN", "0", "fuse_conn off" },
        { "RADIANCE_DS41_ENGRAM_GATHER_AHEAD", "0", "gather_ahead off" },
        { "RADIANCE_DS41_SPLIT_INDEX", "0", "split_index off" },
    };
    {
        SpeedEnv env;
        StepRun s(0, 4, 256);
        REQUIRE_EQ(s.rc, RAD_OK);
        CHECK(steps_ok(s.steps));
    }
    for (const Off& o : offs) {
        const auto is = [&](const char* n) { return !std::strcmp(o.env, n); };
        for (int world : { 1, 2, 4 }) {
            SpeedEnv env;
            const SpeedDecl base = declare_speed(0, world);
            REQUIRE_EQ(base.rc, RAD_OK);
            env.set(o.env, o.val);
            const SpeedDecl r = declare_speed(0, world);
            REQUIRE_EQ(r.rc, RAD_OK);
            CHECK_EQ(r.ar_pcn4, !is("RADIANCE_DS41_AR_PCN4"));
            CHECK_EQ(r.dedup_q, !is("RADIANCE_DS41_DEDUP_Q"));
            CHECK_EQ(r.qkv_multi, !is("RADIANCE_DS41_QKV_MULTI"));
            CHECK_EQ(r.fuse_conn, !is("RADIANCE_DS41_FUSE_CONN"));
            CHECK_EQ(r.gather_ahead, !is("RADIANCE_DS41_ENGRAM_GATHER_AHEAD"));
            CHECK_EQ(r.split_index, !is("RADIANCE_DS41_SPLIT_INDEX"));
            CHECK_EQ(r.trim, is("RADIANCE_DS41_STEP_TRIM") ? 0 : 7);
            CHECK_EQ(r.dsp_cand, is("RADIANCE_DS41_DSPARK_CAND") ? 16 : 32);
            CHECK_EQ(r.dsp_dcand, r.dsp_cand);
            const double qtemp = is("RADIANCE_DS41_COUPLE_QTEMP") ? 0.6 : 0.95;
            CHECK(std::fabs(r.couple_qtemp - qtemp) < 1e-12);
            REQUIRE(r.has_couple);
            CHECK(std::fabs(r.op_qtemp - qtemp) < 1e-12);
            CHECK_EQ(notes_matching(r, "DS41 speed settings:"), 1);
            CHECK(note_has(r, o.note));
            /* The declare graph changes except for settings that only reorder, schedule or pick
             * step launches (DEDUP_Q, ENGRAM_GATHER_AHEAD, AR_PCN4 below four ranks, FUSE_CONN on
             * bf16 weights). */
            if (is("RADIANCE_DS41_DEDUP_Q") || is("RADIANCE_DS41_FUSE_CONN") ||
                is("RADIANCE_DS41_ENGRAM_GATHER_AHEAD") || is("RADIANCE_DS41_SPLIT_INDEX"))
                CHECK_EQ(r.graph, base.graph);
            else if (is("RADIANCE_DS41_AR_PCN4") && world != 4) CHECK_EQ(r.graph, base.graph);
            else CHECK(r.graph != base.graph);
        }
        if (is("RADIANCE_DS41_FUSE_CONN")) {
            /* On bf16 weights FUSE_CONN=0 changes the issued step ops (col+norm vs pcn). */
            SpeedEnv env;
            StepRun on(0, 4, 256, true);
            REQUIRE_EQ(on.rc, RAD_OK);
            CHECK(steps_ok(on.steps));
            env.set(o.env, o.val);
            StepRun off(0, 4, 256, true);
            REQUIRE_EQ(off.rc, RAD_OK);
            CHECK(steps_ok(off.steps));
            CHECK(on.hash() != off.hash());
        }
        if (is("RADIANCE_DS41_DEDUP_Q")) {
            /* Decode takes the qkv_multi launch while QKV_MULTI is on, so exercise the
             * quantiser reuse path with QKV_MULTI=0 and compare DEDUP_Q on against off. */
            SpeedEnv env;
            env.set("RADIANCE_DS41_QKV_MULTI", "0");
            StepRun on(0, 4, 256, true);
            REQUIRE_EQ(on.rc, RAD_OK);
            CHECK(steps_ok(on.steps));
            env.set(o.env, o.val);
            StepRun off(0, 4, 256, true);
            REQUIRE_EQ(off.rc, RAD_OK);
            CHECK(steps_ok(off.steps));
            CHECK(on.hash() != off.hash());
        }
    }
    /* All old values at once (the settings before this change) and strict numeric parsing. */
    {
        SpeedEnv env;
        for (const Off& o : offs) env.set(o.env, o.val);
        env.set("RADIANCE_DS41_CHAIN", "0");
        const SpeedDecl r = declare_speed(0, 4);
        REQUIRE_EQ(r.rc, RAD_OK);
        CHECK(!r.ar_pcn4);
        CHECK(!r.dedup_q);
        CHECK(!r.qkv_multi);
        CHECK(!r.fuse_conn);
        CHECK(!r.gather_ahead);
        CHECK_EQ(r.trim, 0);
        CHECK_EQ(r.dsp_cand, 16);
        CHECK_EQ(r.dsp_dcand, 16);
        CHECK(std::fabs(r.couple_qtemp - 0.6) < 1e-12);
        CHECK(std::fabs(r.op_qtemp - 0.6) < 1e-12);
        CHECK(note_has(r, "chain off"));
        CHECK(note_has(r, "step_trim 0"));
        CHECK(note_has(r, "ar_pcn4 off"));
        CHECK(note_has(r, "dedup_q off"));
        CHECK(note_has(r, "qkv_multi off"));
        CHECK(note_has(r, "couple_qtemp 0.6"));
        CHECK(note_has(r, "dspark_cand 16"));
        CHECK(note_has(r, "fuse_conn off"));
        CHECK(note_has(r, "gather_ahead off"));
    }
    {
        SpeedEnv env;
        env.set("RADIANCE_DS41_DSPARK_CAND", "99");
        env.set("RADIANCE_DS41_COUPLE_QTEMP", "0");
        env.set("RADIANCE_DS41_STEP_TRIM", "9");
        const SpeedDecl r = declare_speed(0, 4);
        REQUIRE_EQ(r.rc, RAD_OK);
        CHECK_EQ(r.dsp_cand, 32);
        CHECK(std::fabs(r.couple_qtemp - 0.95) < 1e-12);
        CHECK_EQ(r.trim, 1);
    }
}

/* A decode step issues the fused window-key op (kv_f: the window key's norm, rope and round trip)
 * right behind the query's second projection (q_b) on every attention layer, so it runs under
 * that GEMV. Beside the query norm it was ordered ahead of q_b, which waits for every dispatch in
 * flight, and held it up. Checked on every rank of one and of three. */
TEST(ds41_fused_window_key_op_is_issued_right_behind_q_b_so_it_runs_under_that_gemv) {
    for (int world : { 1, 3 }) {
        int seen = 0;
        for (int rank = 0; rank < world; ++rank) {
            StepRun s(rank, world);
            REQUIRE_EQ(s.rc, RAD_OK);
            const auto& is = s.steps[0]->issues;
            for (const auto& L : deepseek41::models[rank]->layers) {
                if (!L.kv_f) continue;
                for (size_t i = 0; i < is.size(); ++i) {
                    if (is[i].op != L.kv_f) continue;
                    REQUIRE(i > 0);
                    CHECK_EQ(is[i - 1].op, L.q_b);
                    ++seen;
                }
            }
        }
        CHECK(seen > 0);
    }
}

/* Multi-rate IQR-V4 trellis experts (u2/u3/u4 scrambled out of order) with GlmRouter (including
 * image-span correction_vl), i8a8h dense/shared/Engram projections (K > D), and native MXFP4
 * DSpark drafter experts (a_group 32, ue8m0 activation quantiser) declare, pass shape_probe, and
 * step cleanly at TP1 and TP4. */
TEST(ds41_multirate_iqr_v4_tp4_and_mxfp4_dspark_declare_and_step_cleanly) {
    auto enc_trellis = [](uint32_t cdt, int64_t rows) {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "trellis");
        rad_enc_add_plane(&e, "codes", cdt, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
        const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << (cdt == RAD_U2 ? 15 : 16), 1);
        e.plane[t].block[0] = rows;
        rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
        rad_enc_copy_str(e.transform, "fwht128");
        return e;
    };
    RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8h.transform, "fwht128");
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    /* 16 trunk experts (4 u4, 4 u3, 8 u2 interleaved so stock order is non-contiguous) and 8
     * MXFP4 DSpark experts across 4 ranks, 4 output groups, 4 heads, 512-wide Engram > 256 D. */
    Ds41Meta dm(2, false, true, 3);
    auto set_kv = [&](const char* key, const char* val) {
        for (size_t i = 0; i < dm.k.size(); ++i)
            if (dm.k[i] == key) { dm.v[i] = val; dm.vp[i] = dm.v[i].c_str(); return; }
        dm.k.push_back(key);
        dm.v.push_back(val);
        dm.kp.clear(); dm.vp.clear();
        for (size_t i = 0; i < dm.k.size(); ++i) {
            dm.kp.push_back(dm.k[i].c_str());
            dm.vp.push_back(dm.v[i].c_str());
        }
        dm.meta.n_kv = (int)dm.kp.size();
        dm.meta.kv_key = dm.kp.data();
        dm.meta.kv_val = dm.vp.data();
    };
    set_kv("deepseek41.attention.output_group_count", "4");
    set_kv("deepseek41.attention.q_lora_rank", "128");
    set_kv("deepseek41.attention.output_lora_rank", "128");
    set_kv("deepseek41.expert_count", "16");
    set_kv("deepseek41.expert_feed_forward_length", "256");
    set_kv("deepseek41.dspark.expert_count", "8");
    set_kv("deepseek41.dspark.expert_used_count", "2");
    set_kv("deepseek41.ple.layers", "1");
    set_kv("deepseek41.ple.ngram_size", "3");
    set_kv("deepseek41.ple.heads_per_ngram", "2");
    set_kv("deepseek41.embedding_length_per_layer_input", "128");
    set_kv("deepseek41.engram.pad_token_id", "2");
    set_kv("engram_num_embeddings", "4096");
    set_kv("vision_config.hidden_size", "256");
    set_kv("vision_config.num_attention_heads", "4");
    set_kv("vision_config.intermediate_size", "512");
    set_kv("vision_config.num_hidden_layers", "1");
    set_kv("vision_config.patch_size", "14");
    set_kv("vision_config.downsample_ratio", "3");
    set_kv("vision_config.rope_theta", "10000");
    dm.meta.n_expert = 16;

    auto setup_builder = [&](RadBuilder& b) {
        b.kv_block = 2;
        /* First match in b.encs wins (arch_fakes.h: substring match in order). */
        b.encs.clear();
        b.encs.push_back({ "blk.3.ffn_gate_up_exps", mx });
        b.encs.push_back({ "blk.3.ffn_down_exps", mx });
        /* Layer 1: interleaved u2/u3/u4 experts (4 u4, 4 u3, 8 u2). */
        for (int e = 0; e < 16; ++e) {
            const uint32_t gu_dt = (e % 2 == 0) ? RAD_U2 : RAD_U3;
            const uint32_t dn_dt = (e % 4 == 1) ? RAD_U4 : gu_dt;
            b.encs.push_back({ "blk.1.ffn_gate_up_exps." + std::to_string(e) + ".weight",
                               enc_trellis(gu_dt, 256) });
            b.encs.push_back({ "blk.1.ffn_down_exps." + std::to_string(e) + ".weight",
                               enc_trellis(dn_dt, 256) });
        }
        b.encs.push_back({ "ffn_gate_up_exps", enc_trellis(RAD_U2, 256) });
        b.encs.push_back({ "ffn_down_exps", enc_trellis(RAD_U2, 256) });
        b.encs.push_back({ "ffn_gate_up_shexp", i8h });
        b.encs.push_back({ "ffn_down_shexp", i8h });
        b.encs.push_back({ "engram_kv.weight", i8h });
        b.encs.push_back({ "attn_q_a.weight", i8h });
        b.encs.push_back({ "attn_q_b.weight", i8h });
        b.encs.push_back({ "attn_kv.weight", i8h });
        b.encs.push_back({ "attn_compressor_kv.weight", i8h });
        b.encs.push_back({ "indexer.attn_q_b.weight", i8h });
        b.encs.push_back({ "attn_output_a.", i8h });
        b.encs.push_back({ "attn_output_b.weight", i8h });
        b.encs.push_back({ "dspark.fc.weight", i8h });
        std::vector<float> prof(16);
        for (int e = 0; e < 16; ++e) prof[(size_t)e] = (float)(e + 1);
        b.expert_profile[1] = prof;
    };

    for (int world : { 1, 2, 4 }) {
        std::vector<int32_t> rank0_order;
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            setup_builder(b);
            RadBuildCtx c = ds41_ctx(RAD_F8E4M3, rank, world);
            c.max_spec = 3;
            c.max_enc_patches = 36;
            c.draft_coupling = 1;
            setenv("RADIANCE_DS41_AR_PCN4", "1", 1);
            setenv("RADIANCE_DS41_DEDUP_Q", "1", 1);
            setenv("RADIANCE_DS41_QKV_MULTI", "1", 1);
            REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);

            const auto& m = *deepseek41::models[rank];
            /* Layer 1 has 3 distinct cohorts (u2/u2, u3/u4, u3/u3): at world <= 2 every rank gets
             * all 3 cohorts (even lengths); at world == 4 the 4 u4 and 4 u3 split as pairs across
             * 2 ranks each while u2 spans the rest, so every rank has >= 1 even cohort. */
            const auto& coh = m.layers[1].moe.cohorts;
            CHECK(coh.size() >= (world <= 2 ? (size_t)3 : (size_t)1));
            int64_t sum_len = 0;
            for (const auto& co : coh) {
                CHECK_EQ(co.len % 2, (int64_t)0);
                sum_len += co.len;
            }
            CHECK_EQ(sum_len, (int64_t)(16 / world));

            /* GlmRouter reorders projection, correction, and correction_vl identically across ranks. */
            const RecWeight* rw_ = nullptr;
            const RecWeight* rc_ = nullptr;
            const RecWeight* rv_ = nullptr;
            for (const auto& w : b.weights) {
                if (w.name == "blk.1.glm_router.weight") rw_ = &w;
                if (w.name == "blk.1.glm_router.correction") rc_ = &w;
                if (w.name == "blk.1.glm_router.correction_vl") rv_ = &w;
            }
            REQUIRE(rw_ != nullptr);
            REQUIRE(rc_ != nullptr);
            REQUIRE(rv_ != nullptr);
            CHECK_EQ(rw_->row_order.size(), (size_t)16);
            CHECK(rw_->row_order == rc_->row_order);
            CHECK(rw_->row_order == rv_->row_order);
            if (rank == 0) rank0_order = rw_->row_order;
            else CHECK(rw_->row_order == rank0_order);

            /* DSpark stage blk.3 uses native MXFP4 (mxfp4a8 at a_group 32). */
            REQUIRE_EQ(m.dsp.st.size(), (size_t)1);
            REQUIRE_EQ(m.dsp.st[0].moe.cohorts.size(), (size_t)1);
            const RecOp* mgu = b.op_of(m.dsp.st[0].moe.cohorts[0].op[0]);
            const RecOp* mdn = b.op_of(m.dsp.st[0].moe.cohorts[0].op[1]);
            REQUIRE(mgu != nullptr);
            REQUIRE(mdn != nullptr);
            CHECK_EQ(pstr(mgu, "dtype"), std::string("mxfp4a8"));
            CHECK_EQ(pint(mgu, "a_group"), (int64_t)32);
            CHECK_EQ(pstr(mdn, "dtype"), std::string("mxfp4a8"));
            CHECK_EQ(pint(mdn, "a_group"), (int64_t)32);

            /* Sizing declare (shape_probe) matches the full graph op-for-op. */
            RadBuilder small;
            setup_builder(small);
            RadBuildCtx sc = c;
            sc.max_tok = 8;
            sc.shape_probe = 1;
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &sc), RAD_OK);
            unsetenv("RADIANCE_DS41_AR_PCN4");
            unsetenv("RADIANCE_DS41_DEDUP_Q");
            unsetenv("RADIANCE_DS41_QKV_MULTI");
            CHECK_EQ(ops_differing(b, small, 8), 0);

            /* Trunk decode + prefill + DSpark context + DSpark query step cleanly. */
            auto dec = kit(b, { 4 }, {}, 0);
            auto pre = kit(b, {}, { 12 }, 0);
            auto dctx = context_pass(b, *dec);
            auto dqry = query_pass(b, 1, 3, 3);
            const auto steps = run_passes(
                b, deepseek41::step, { dec.get(), pre.get(), dctx.get(), dqry.get() }, rank, world);
            CHECK(steps_ok(steps));
            for (const std::string& lf : lint_step(b, view(steps))) {
                CHECK(lf.find("gemm_nt_q") == std::string::npos);
                CHECK(lf.find("had_quant_act_i8g") == std::string::npos);
            }
            int n_gemm_q = 0, n_qkv_multi = 0, n_couple = 0, n_ar_pcn = 0;
            for (const auto& st : steps) {
                for (const auto& is : st->issues) {
                    const RecOp* ro = b.op_of(is.op);
                    if (ro && ro->op == "gemm_nt_q") {
                        CHECK_EQ((int)is.opd.size(), 7);
                        /* libr4d's gemm_nt_q writes C[r*N + c] with no output pitch, so y (operand 4)
                         * must span every column of its destination buffer even when m.gr > 1. */
                        CHECK_EQ(is.opd[4].cols, (int64_t)0);
                        ++n_gemm_q;
                    } else if (ro && ro->op == "gemm_nt_q_multi") {
                        CHECK_EQ((int)is.opd.size(), 21);
                        ++n_qkv_multi;
                    } else if (ro && ro->op == "dflash_couple_propose") {
                        CHECK_EQ((int)is.opd.size(), 10);
                        ++n_couple;
                    } else if (ro && (ro->op == "ar_mhc_post_collapse_rmsnorm" ||
                                      ro->op == "ar_mhc_post_collapse_rmsnorm_had_quant_i8g")) {
                        ++n_ar_pcn;
                    }
                }
            }
            CHECK(n_gemm_q > 0);
            CHECK(n_qkv_multi >= 4);
            CHECK_EQ(n_couple, 1);
            if (world == 4) CHECK(n_ar_pcn >= 5);
        }
    }
}

/* The fused MXFP4 gate_up + clamped SwiGLU + per-32 FP8 quant op (moe_gemm_q_swiglu_fp8) is
 * declared and issued in the DSpark query pass's small-M band; it stays optional, so an engine
 * without the op, a refused op, or a step past the launcher's band falls back to the unfused
 * moe_gemm_q + swiglu_clamped_quant_fp8 pair without failing the step. */
TEST(ds41_dspark_mxfp4_swiglu_fp8_fused_and_fallbacks) {
    auto enc_trellis = [](uint32_t cdt, int64_t rows) {
        RadEncoding e{};
        rad_enc_clear(&e);
        rad_enc_copy_str(e.scheme, "trellis");
        rad_enc_add_plane(&e, "codes", cdt, 1, 1);
        rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
        const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << (cdt == RAD_U2 ? 15 : 16), 1);
        e.plane[t].block[0] = rows;
        rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
        rad_enc_copy_str(e.transform, "fwht128");
        return e;
    };
    RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8h.transform, "fwht128");
    const RadEncoding mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);

    Ds41Meta dm(2, false, true, 3);
    auto set_kv = [&](const char* key, const char* val) {
        for (size_t i = 0; i < dm.k.size(); ++i)
            if (dm.k[i] == key) { dm.v[i] = val; dm.vp[i] = dm.v[i].c_str(); return; }
        dm.k.push_back(key);
        dm.v.push_back(val);
        dm.kp.clear(); dm.vp.clear();
        for (size_t i = 0; i < dm.k.size(); ++i) {
            dm.kp.push_back(dm.k[i].c_str());
            dm.vp.push_back(dm.v[i].c_str());
        }
        dm.meta.n_kv = (int)dm.kp.size();
        dm.meta.kv_key = dm.kp.data();
        dm.meta.kv_val = dm.vp.data();
    };
    set_kv("deepseek41.attention.output_group_count", "4");
    set_kv("deepseek41.attention.q_lora_rank", "128");
    set_kv("deepseek41.attention.output_lora_rank", "128");
    set_kv("deepseek41.expert_count", "16");
    set_kv("deepseek41.expert_feed_forward_length", "256");
    set_kv("deepseek41.dspark.expert_count", "8");
    set_kv("deepseek41.dspark.expert_used_count", "2");
    set_kv("deepseek41.ple.layers", "1");
    set_kv("deepseek41.ple.ngram_size", "3");
    set_kv("deepseek41.ple.heads_per_ngram", "2");
    set_kv("deepseek41.embedding_length_per_layer_input", "128");
    set_kv("deepseek41.engram.pad_token_id", "2");
    set_kv("engram_num_embeddings", "4096");
    set_kv("vision_config.hidden_size", "256");
    set_kv("vision_config.num_attention_heads", "4");
    set_kv("vision_config.intermediate_size", "512");
    set_kv("vision_config.num_hidden_layers", "1");
    set_kv("vision_config.patch_size", "14");
    set_kv("vision_config.downsample_ratio", "3");
    set_kv("vision_config.rope_theta", "10000");
    dm.meta.n_expert = 16;

    auto setup_builder = [&](RadBuilder& b) {
        b.kv_block = 2;
        b.encs.clear();
        b.encs.push_back({ "blk.3.ffn_gate_up_exps", mx });
        b.encs.push_back({ "blk.3.ffn_down_exps", mx });
        for (int e = 0; e < 16; ++e) {
            const uint32_t gu_dt = (e % 2 == 0) ? RAD_U2 : RAD_U3;
            const uint32_t dn_dt = (e % 4 == 1) ? RAD_U4 : gu_dt;
            b.encs.push_back({ "blk.1.ffn_gate_up_exps." + std::to_string(e) + ".weight",
                               enc_trellis(gu_dt, 256) });
            b.encs.push_back({ "blk.1.ffn_down_exps." + std::to_string(e) + ".weight",
                               enc_trellis(dn_dt, 256) });
        }
        b.encs.push_back({ "ffn_gate_up_exps", enc_trellis(RAD_U2, 256) });
        b.encs.push_back({ "ffn_down_exps", enc_trellis(RAD_U2, 256) });
        b.encs.push_back({ "ffn_gate_up_shexp", i8h });
        b.encs.push_back({ "ffn_down_shexp", i8h });
        b.encs.push_back({ "engram_kv.weight", i8h });
        b.encs.push_back({ "attn_q_a.weight", i8h });
        b.encs.push_back({ "attn_q_b.weight", i8h });
        b.encs.push_back({ "attn_kv.weight", i8h });
        b.encs.push_back({ "attn_compressor_kv.weight", i8h });
        b.encs.push_back({ "indexer.attn_q_b.weight", i8h });
        b.encs.push_back({ "attn_output_a.", i8h });
        b.encs.push_back({ "attn_output_b.weight", i8h });
        b.encs.push_back({ "dspark.fc.weight", i8h });
        std::vector<float> prof(16);
        for (int e = 0; e < 16; ++e) prof[(size_t)e] = (float)(e + 1);
        b.expert_profile[1] = prof;
    };
    auto declare = [&](RadBuilder& b, int world, int max_seqs, int max_tok) {
        RadBuildCtx c = ds41_ctx(RAD_F8E4M3, 0, world);
        c.max_spec = 3;
        c.max_enc_patches = 36;
        c.draft_coupling = 1;
        c.max_seqs = max_seqs;
        c.max_tok = max_tok;
        return deepseek41::declare(&b, &dm.meta, &c);
    };
    auto issued_handle = [](const RadCtx& ctx, rad_op h) {
        for (const auto& is : ctx.issues)
            if (is.op == h) return true;
        return false;
    };
    setenv("RADIANCE_DS41_AR_PCN4", "1", 1);
    setenv("RADIANCE_DS41_DEDUP_Q", "1", 1);
    setenv("RADIANCE_DS41_QKV_MULTI", "1", 1);

    for (int world : { 1, 4 }) {
        RadBuilder b;
        setup_builder(b);
        REQUIRE_EQ(declare(b, world, 2, 64), RAD_OK);
        const auto& m = *deepseek41::models[0];
        REQUIRE_EQ(m.dsp.st.size(), (size_t)1);
        const auto& moe = m.dsp.st[0].moe;
        CHECK(moe.op_gu_swiglu_fp8 != 0);
        const RecOp* fop = b.op_of(moe.op_gu_swiglu_fp8);
        REQUIRE(fop != nullptr);
        CHECK_EQ(fop->op, std::string("moe_gemm_q_swiglu_fp8"));
        CHECK_EQ(pint(fop, "N"), (int64_t)512);
        CHECK_EQ(pint(fop, "N_odd"), (int64_t)512);
        CHECK_EQ(pint(fop, "K"), (int64_t)256);
        CHECK_EQ(pint(fop, "K_odd"), (int64_t)256);
        CHECK_EQ(pint(fop, "parts"), (int64_t)2);
        CHECK_EQ(pint(fop, "a_group"), (int64_t)32);
        CHECK_EQ(pint(fop, "out_group"), (int64_t)32);
        CHECK_EQ(pint(fop, "ue8m0"), (int64_t)0);
        CHECK_EQ(pstr(fop, "dtype"), std::string("mxfp4a8"));
        CHECK_EQ(pstr(fop, "a_order"), std::string("token"));
        CHECK(std::fabs(pflt(fop, "limit") - 10.0) < 1e-9);
        CHECK_EQ(pint(fop, "n_expert"), (int64_t)(8 / world));
        CHECK_EQ(pint(fop, "top_k"), (int64_t)2);
        REQUIRE(param(fop, "M") != nullptr);
        CHECK_EQ(param(fop, "M")->ihi, m.dsp.Q);
        if (world > 1) CHECK_EQ(pint(fop, "no_zero_tail"), (int64_t)1);
        else CHECK(param(fop, "no_zero_tail") == nullptr);
        const RecOp* unf = b.op_of(moe.cohorts[0].op[0]);
        REQUIRE(unf != nullptr);
        CHECK_EQ(unf->op, std::string("moe_gemm_q"));
        CHECK_EQ(pstr(unf, "dtype"), std::string("mxfp4a8"));

        auto dqry = query_pass(b, 1, 3, 3);
        const auto steps = run_passes(b, deepseek41::step, { dqry.get() }, 0, world);
        REQUIRE(steps_ok(steps));
        CHECK(issue_of(b, *steps[0], "moe_gemm_q_swiglu_fp8") != nullptr);
        CHECK(issue_of(b, *steps[0], "swiglu_clamped_quant_fp8") == nullptr);
    }

    /* mode 0: the library does not declare the fused op; 1: the op is declared but refused;
     * 2: a query pass past the launcher's small-M band. All three fall back to the pair. */
    for (int mode : { 0, 1, 2 }) {
        RadBuilder b;
        setup_builder(b);
        if (mode == 0) b.undeclared.insert("moe_gemm_q_swiglu_fp8");
        if (mode == 1) b.refuse.insert("moe_gemm_q_swiglu_fp8");
        REQUIRE_EQ(declare(b, 1, mode == 2 ? 128 : 2, mode == 2 ? 384 : 64), RAD_OK);
        const auto& m = *deepseek41::models[0];
        REQUIRE_EQ(m.dsp.st.size(), (size_t)1);
        const auto& moe = m.dsp.st[0].moe;
        if (mode == 0) {
            CHECK_EQ(moe.op_gu_swiglu_fp8, (rad_op)0);
            CHECK_EQ(count_op(b, "moe_gemm_q_swiglu_fp8"), 0);
            bool asked = false;
            for (const auto& s : b.asked_undeclared) asked |= s == "moe_gemm_q_swiglu_fp8";
            CHECK(!asked);   /* gated by rad_op_declared, like the other optional fusions */
        } else if (mode == 1) {
            CHECK_EQ(moe.op_gu_swiglu_fp8, (rad_op)0);
            const RecOp* fop = find_op(b, "moe_gemm_q_swiglu_fp8");
            REQUIRE(fop != nullptr);
            CHECK(!fop->resolved);
            CHECK(fop->optional);
        } else {
            CHECK_EQ(m.dsp.Q, (int64_t)384);
            CHECK(moe.op_gu_swiglu_fp8 != 0);
        }
        const int64_t nseq = mode == 2 ? 128 : 1;
        auto dqry = query_pass(b, nseq, 3, 3);
        const auto steps = run_passes(b, deepseek41::step, { dqry.get() }, 0, 1);
        REQUIRE(steps_ok(steps));
        CHECK(issue_of(b, *steps[0], "moe_gemm_q_swiglu_fp8") == nullptr);
        CHECK(issued_handle(*steps[0], moe.cohorts[0].op[0]));
        CHECK(issue_of(b, *steps[0], "swiglu_clamped_quant_fp8") != nullptr);
        for (const std::string& lf : lint_step(b, view(steps)))
            CHECK(lf.find("null op") == std::string::npos);
    }
    unsetenv("RADIANCE_DS41_AR_PCN4");
    unsetenv("RADIANCE_DS41_DEDUP_Q");
    unsetenv("RADIANCE_DS41_QKV_MULTI");
}

/* The HF vision checkpoint stores vision.patch_embed.proj.weight at 3*14*14 = 588 columns, while
 * gemm_nt_bias requires 8-aligned K = 592. v.patch.weight must declare a RAD_MAP_PAD name map along
 * dim 1 to patch_dim so rad-convert zero-pads the 4 tail columns automatically. */
TEST(ds41_vision_patch_weight_declares_column_pad_to_multiple_of_eight) {
    Ds41Meta dm(2);
    const std::pair<const char*, const char*> vkv[] = {
        { "vision_config.hidden_size", "1024" },
        { "vision_config.num_attention_heads", "16" },
        { "vision_config.intermediate_size", "2816" },
        { "vision_config.num_hidden_layers", "2" },
        { "vision_config.patch_size", "14" },
        { "vision_config.downsample_ratio", "3" },
        { "vision_config.rope_theta", "10000" },
    };
    for (const auto& e : vkv) { dm.k.push_back(e.first); dm.v.push_back(e.second); }
    dm.kp.clear();
    dm.vp.clear();
    for (size_t i = 0; i < dm.k.size(); ++i) {
        dm.kp.push_back(dm.k[i].c_str());
        dm.vp.push_back(dm.v[i].c_str());
    }
    dm.meta.n_kv = (int)dm.kp.size();
    dm.meta.kv_key = dm.kp.data();
    dm.meta.kv_val = dm.vp.data();

    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_enc_patches = 81;
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);

    const RecMap* patch_map = nullptr;
    for (const auto& mp : b.maps) {
        if (mp.declared == "v.patch.weight") patch_map = &mp;
    }
    REQUIRE(patch_map != nullptr);
    CHECK_EQ(patch_map->mode, (int)RAD_MAP_PAD);
    /* pearce: the .rad's already-padded name first, the HF name second (map_pad_alt). */
    REQUIRE_EQ(patch_map->src.size(), (size_t)2);
    CHECK_EQ(patch_map->src[0], std::string("engram.vision_patch_embed_padded"));
    CHECK_EQ(patch_map->src[1], std::string("vision.patch_embed.proj.weight"));
    CHECK_EQ(patch_map->concat_dim, 1);
    CHECK_EQ(patch_map->src_rows[0], (int64_t)592);

    const RecWeight* patch_w = nullptr;
    for (const auto& w : b.weights) {
        if (w.name == "v.patch.weight") patch_w = &w;
    }
    REQUIRE(patch_w != nullptr);
    CHECK_EQ(patch_w->d.rank, (uint32_t)2);
    CHECK_EQ(patch_w->d.shape[0], (int64_t)1024);
    CHECK_EQ(patch_w->d.shape[1], (int64_t)592);
}

/* ==================================================================== the CED prefill skip */

/* A prompt chunk shaped as ced_skip_after_layer reads one: one sequence, no logits, no checkpoint. */
namespace {
RadBatch prefill_chunk(int64_t n_tok, int64_t n_ahead) {
    RadBatch b{};
    b.phase = RAD_PHASE_PREFILL;
    b.n_seq = 1;
    b.n_tok = n_tok;
    b.n_ahead = n_ahead;
    /* No snapshot lies before the prompt's end (RadBatch::ckpt_next), so the lookahead test alone
     * decides: the shape of a chunk in the prompt's last stretch. */
    b.ckpt_next = -1;
    return b;
}
}  // namespace

TEST(ds41_ced_selector_is_per_declare_and_rejects_conflicts) {
    SpeedEnv env;
    const char* mode = "RADIANCE_DS41_CED_MODE";
    for (const char* value : { "stock", "lab", "replay" }) {
        env.set(mode, value);
        const auto r = declare_speed(0, 1);
        REQUIRE_EQ(r.rc, RAD_OK);
        CHECK(note_has(r, std::string("ced_mode ") + value));
    }
    const auto refuses = [&](const char* name, const char* value) {
        env.set(name, value);
        int rc = RAD_OK;
        const auto err = stderr_of([&] { rc = declare_speed(0, 1).rc; });
        CHECK_EQ(rc, RAD_E_INVAL);
        CHECK(err.find(name) != std::string::npos);
        CHECK(err.find("stock|lab|replay") != std::string::npos);
    };
    for (const char* bad : { "", "REPLAY", "lab ", "unknown" }) refuses(mode, bad);
    unsetenv(mode);
    for (const char* legacy : { "RADIANCE_DS41_CED_SKIP", "RADIANCE_DS41_CED_COMPACT",
                                "RADIANCE_DS41_CED_REPLAY" }) {
        for (const char* v : { "0", "1", "off" }) refuses(legacy, v);
        env.set(legacy, "");
    }
    const auto r = declare_speed(0, 1);
    REQUIRE_EQ(r.rc, RAD_OK);
    CHECK(note_has(r, "ced_mode stock"));
    env.set(mode, "replay");
    refuses("RADIANCE_DS41_CED_REPLAY", "1");
}

TEST(ds41_ced_lab_skip_is_gated_by_lookahead_and_checkpoints) {
    SpeedEnv env;
    env.set("RADIANCE_DS41_CED_MODE", "lab");
    env.set("RADIANCE_DS41_TRACE", "1");
    Ds41Meta dm(2, false, false, 4);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_tok = 4096;
    REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &build), RAD_OK);
    const deepseek41::Model* m = deepseek41::models[0].get();
    REQUIRE(m != nullptr);
    /* Four layers, the kv and index source at layer 1: the cut is after layer 1, and the lookahead
     * it needs is (4 - 1) * 128 = 384 tokens. */
    CHECK_EQ(deepseek41::ced_skip_layer(m->c), 1);
    CHECK_EQ(deepseek41::ced_skip_margin(m->c, 1), 384);

    RadBatch chunk = prefill_chunk(32, 384);
    env.set("RADIANCE_DS41_CED_MODE", "stock");  /* a live Model keeps its selection */
    CHECK(deepseek41::ced_plan(*m, chunk, nullptr).path == deepseek41::CedPath::Skip);
    auto k = kit(b, {}, { 32 });
    k->b.n_out = 0;
    k->b.n_ahead = 384;
    k->b.ckpt_next = -1;
    const auto trace = stderr_of([&] {
        const auto steps = run_passes(b, deepseek41::step, { k.get() });
        CHECK(steps_ok(steps));
        for (const auto& i : steps[0]->issues)
            CHECK(i.op != m->layers[1].attn && i.op != m->layers[2].mix_f);
    });
    CHECK(trace.find("deepseek41: ced_trace mode=lab path=skip fallback=none") == 0);
    /* One token under the margin, and the chunk stays a full pass. */
    RadBatch short_ahead = prefill_chunk(32, 383);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &short_ahead), -1);
    /* A chunk that writes a checkpoint, or holds one inside it, runs every layer. */
    RadBatch ckpt = prefill_chunk(32, 384);
    ckpt.n_checkpoints = 1;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &ckpt), -1);
    RadBatch cut = prefill_chunk(32, 384);
    cut.ckpt_cut = 8;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &cut), -1);
    /* Rows of logits, a second sequence, a short chunk and a decode step never skip. */
    RadBatch out = prefill_chunk(32, 384);
    out.n_out = 1;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &out), -1);
    RadBatch two = prefill_chunk(32, 384);
    two.n_seq = 2;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &two), -1);
    RadBatch tiny = prefill_chunk(16, 384);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &tiny), -1);
    RadBatch dec = prefill_chunk(32, 384);
    dec.phase = RAD_PHASE_DECODE;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &dec), -1);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, nullptr), -1);

    /* RadBatch::ckpt_next: a snapshot within the margin past the chunk's end needs the chunks
     * under it to have run every layer, so the skip stands down there; 0 is "cannot say", which
     * is a refusal too, and -1 (no snapshot before the prompt ends) leaves n_ahead to decide. */
    RadBatch at_ckpt = prefill_chunk(32, 384);
    at_ckpt.ckpt_next = 0;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &at_ckpt), -1);
    RadBatch near_ckpt = prefill_chunk(32, 384);
    near_ckpt.ckpt_next = 383;   /* one under the margin */
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &near_ckpt), -1);
    RadBatch clear_ckpt = prefill_chunk(32, 384);
    clear_ckpt.ckpt_next = 384;
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &clear_ckpt), 1);

    RadBatch window_wide = prefill_chunk(32, 128);
    CHECK_EQ(deepseek41::ced_skip_after_layer(m->c, &window_wide), -1);
}

/* ==================================================================== the head's stored encoding */
namespace {

RadEncoding ds41_head_iq8r() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* One launch of an IQ8R head's op as the step issued it: `n` rows, and the offset and row count of the
 * operands that carry the rows (the activation in, the bf16 out, or the f32 logits out). */
struct HeadLaunch {
    std::string op;
    int64_t n = 0;
    long long off_in = 0, off_out = 0;
    int64_t rows_in = 0, rows_out = 0;
};

struct HeadDecl {
    int rc = RAD_OK;
    RadBuilder b;
    uint64_t graph = 0;
    int logits_gemm = 0, head_q = 0, head_quant = 0, head_cast = 0, issued_head_q = 0;
    int issued_quant = 0, issued_cast = 0, issued_logits_gemm = 0;
    bool head_bufs = false;
    long long max_head_m = 0;               /* the widest M any IQ8R head op declares */
    int head_ops = 0, head_ops_over_cap = 0;   /* IQ8R head ops declared, and those declaring M past 64 */
    std::vector<HeadLaunch> trunk, drafter;   /* the head launches of the trunk step / the drafter's query pass */
};

long long pint(const RecOp& o, const char* key) {
    for (const RecParam& p : o.p)
        if (p.key == key) return p.ival;
    return -1;
}
long long pmax(const RecOp& o, const char* key) {
    for (const RecParam& p : o.p)
        if (p.key == key) return p.kind == RAD_P_RANGE ? p.ihi : p.ival;
    return -1;
}

bool is_head_op(const RecOp& o) {
    return (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) ||
           (o.op == "had_quant_act_i8g" && pint(o, "group") == 256) ||
           (o.op == "cast" && pint(o, "n") == 1200);
}

/* The head launches in a step's issue list: the in/out operands are the activation in and the output
 * written, by op (quantiser: opd 0 -> opd 1; gemm: opd 0 -> opd 4; cast: opd 0 -> opd 1). */
std::vector<HeadLaunch> head_launches(const RadBuilder& b, const RadCtx& step) {
    std::vector<HeadLaunch> out;
    for (const auto& is : step.issues) {
        const RecOp* ro = b.op_of(is.op);
        if (!ro || !is_head_op(*ro)) continue;
        HeadLaunch h;
        h.op = ro->op;
        h.n = is.n;
        const size_t o = ro->op == "gemm_nt_q" ? 4 : 1;
        if (is.opd.size() <= o) continue;
        h.off_in = is.opd[0].offset;
        h.rows_in = is.opd[0].rows;
        h.off_out = is.opd[o].offset;
        h.rows_out = is.opd[o].rows;
        out.push_back(h);
    }
    return out;
}

/* A declare with the drafter on (so the trunk's and the drafter's heads both declare) and `head`
 * as output.weight's stored encoding (none: the bf16 table), then one decode step of `seqs`
 * sequences each of one row (`dq_len` 1) or a verify of block + 1. `block` is the drafter's block and
 * max_spec (published16: 5, 16 seqs, so 96 trunk and 80 drafter logit rows). `drafter_pass` also runs
 * the drafter's context and query passes (every sequence one block, all `block` rows sampled). */
std::unique_ptr<HeadDecl> declare_head(const RadEncoding* head, int seqs = 2, int block = 3,
                                       int max_tok = 64, int dq_len = 1, bool drafter_pass = false) {
    auto r = std::make_unique<HeadDecl>();
    Ds41Meta dm(2, false, true, 3, false, 1, block);
    MetaKV mk(dm.meta);
    RadBuilder& b = r->b;
    b.kv_block = 2;
    ds41_encs(b);
    if (head) b.encs.push_back({ "output.weight", *head });
    RadBuildCtx c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = max_tok;
    c.max_seqs = seqs;
    c.max_spec = block;
    c.draft_coupling = 1;
    const std::string err = stderr_of([&] { r->rc = deepseek41::declare(&b, mk.meta(), &c); });
    if (r->rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return r; }
    r->graph = graph_hash(b);
    r->head_bufs = find_b(b, "head_q8") || find_b(b, "head_s8") || find_b(b, "head_bf16");
    for (const RecOp& o : b.ops) {
        if (o.op == "logits_gemm" || o.op == "logits_gemm_ggml") ++r->logits_gemm;
        if (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) ++r->head_q;
        if (o.op == "had_quant_act_i8g" && pint(o, "group") == 256) ++r->head_quant;
        if (o.op == "cast" && pint(o, "n") == 1200) ++r->head_cast;
        if (is_head_op(o)) {
            r->max_head_m = std::max(r->max_head_m, pmax(o, "M"));
            ++r->head_ops;
            if (pmax(o, "M") > 64) ++r->head_ops_over_cap;
        }
    }
    auto dec = kit(b, std::vector<int>((size_t)seqs, dq_len), {});
    std::vector<std::unique_ptr<Kit>> extra;
    std::vector<const Kit*> passes = { dec.get() };
    if (drafter_pass) {
        extra.push_back(context_pass(b, *dec));
        extra.push_back(query_pass(b, seqs, block, block));
        for (auto& k : extra) passes.push_back(k.get());
    }
    const auto steps = run_passes(b, deepseek41::step, passes, 0, 1);
    for (const auto& is : steps[0]->issues) {
        const RecOp* ro = b.op_of(is.op);
        if (!ro) continue;
        if (ro->op == "gemm_nt_q" && pint(*ro, "group") == 256 && pint(*ro, "N") == 1200)
            ++r->issued_head_q;
        if (ro->op == "had_quant_act_i8g" && pint(*ro, "group") == 256) ++r->issued_quant;
        if (ro->op == "cast" && pint(*ro, "n") == 1200) ++r->issued_cast;
        if (ro->op == "logits_gemm" || ro->op == "logits_gemm_ggml") ++r->issued_logits_gemm;
    }
    r->trunk = head_launches(b, *steps[0]);
    if (drafter_pass) r->drafter = head_launches(b, *steps.back());
    return r;
}

}  // namespace

/* A head stored any way but IQ8R declares the ops it always did (logits_gemm in the trunk and the
 * drafter, nothing of the IQ8R head's buffers); an IQ8R head replaces both with the wide int8 pair,
 * gemm_nt_q at i8a8h and a cast to the f32 logits, as ernie55's head is read. */
TEST(ds41_iq8r_head_declares_the_i8a8h_gemm_and_other_heads_declare_as_before) {
    const auto plain = declare_head(nullptr);
    RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(i8h.transform, "fwht128");
    const auto i8 = declare_head(&i8h);
    const RadEncoding iq8r = ds41_head_iq8r();
    const auto q = declare_head(&iq8r);
    REQUIRE_EQ(plain->rc, RAD_OK);
    REQUIRE_EQ(i8->rc, RAD_OK);
    REQUIRE_EQ(q->rc, RAD_OK);

    /* bf16 and plain-int8-rotated heads: the same op names in the same order, no iq8r buffer. */
    CHECK(op_names(plain->b) == op_names(i8->b));
    CHECK_EQ(plain->logits_gemm, 2);
    CHECK_EQ(i8->logits_gemm, 2);
    for (const HeadDecl* h : { plain.get(), i8.get() }) {
        CHECK(!h->head_bufs);
        CHECK_EQ(h->head_q, 0);
        CHECK_EQ(h->head_quant, 0);
        CHECK_EQ(h->head_cast, 0);
        CHECK_EQ(h->issued_head_q, 0);
        CHECK_EQ(h->issued_quant, 0);
        CHECK_EQ(h->issued_cast, 0);
        CHECK_EQ(h->issued_logits_gemm, 1);   /* a decode step issues the trunk's head */
    }
    /* Golden hashes updated for v2.12.0 rebase (d.tokens read on dflash_couple_propose +
     * optional fused ops): a bf16 or int8 head's graph is unaffected by the IQ8R head path. */
    CHECK_EQ(plain->graph, (uint64_t)0x5cac012bdca6d0feULL);
    CHECK_EQ(i8->graph, (uint64_t)0xfb807c919b41db98ULL);
    std::fprintf(stderr, "ds41 head graph hash: bf16 %016llx i8 %016llx iq8r %016llx\n",
                 (unsigned long long)plain->graph, (unsigned long long)i8->graph,
                 (unsigned long long)q->graph);

    /* IQ8R: the trunk's and the drafter's heads are both the quantiser, i8a8h GEMM and cast. */
    CHECK(q->head_bufs);
    CHECK_EQ(q->logits_gemm, 0);
    CHECK_EQ(q->head_q, 2);
    CHECK_EQ(q->head_quant, 2);
    CHECK_EQ(q->head_cast, 2);
    /* a decode step issues the trunk's head whole: quantiser, i8a8h gemm, cast, and no logits_gemm */
    CHECK_EQ(q->issued_head_q, 1);
    CHECK_EQ(q->issued_quant, 1);
    CHECK_EQ(q->issued_cast, 1);
    CHECK_EQ(q->issued_logits_gemm, 0);
    for (const RecOp& o : q->b.ops)
        if (o.op == "gemm_nt_q" && pint(o, "group") == 256 && pint(o, "N") == 1200) {
            CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
            CHECK_EQ(pint(o, "K"), 256);
            CHECK_EQ((int)o.w.size(), 2);
        }
}

/* An IQ8R head's rows past 64 have no device kernel (libr4d serves group 256 at M <= 64, or any M at
 * N % 128 only, and the shard's N is 32,320 at TP4), so the head's quantiser, GEMM and cast are
 * declared at M <= 64 and a step of more rows issues them in slices of at most 64. published16 (16 seqs,
 * block 5) is 96 trunk logit rows and 80 drafter rows; a step of 64 or fewer issues each op once, on
 * rows [0, n), as before. What this test shows is the declared M and the operands each launch was
 * issued with; that each slice's kernel writes the rows where these operands say is a device fact no
 * host test reaches (the card plan's u1-smoke checks coherent output at published16). */
TEST(ds41_iq8r_head_declares_and_issues_at_most_64_rows_a_launch) {
    const RadEncoding iq8r = ds41_head_iq8r();
    constexpr long long D = 256, V = 1200, S = D / 256;   /* n_embd, this rank's vocab, scale groups a row */

    /* published16: 16 seqs x (5 + 1) = 96 trunk rows, 16 x 5 = 80 drafter rows. */
    const auto big = declare_head(&iq8r, 16, 5, 256, 6, true);
    REQUIRE_EQ(big->rc, RAD_OK);
    CHECK_EQ(big->head_quant, 2);
    CHECK_EQ(big->head_q, 2);
    CHECK_EQ(big->head_cast, 2);
    /* unsliced, the trunk's three ops declare M 1..96 and the drafter's three M 1..80, a band libr4d
     * has no row for; sliced, all six declare M 1..64 */
    CHECK_EQ(big->head_ops, 6);
    CHECK_EQ(big->head_ops_over_cap, 0);
    CHECK_EQ(big->max_head_m, 64LL);
    /* a trunk step of 96 rows: two launches of each op, 64 rows then 32, at the matching offsets */
    REQUIRE_EQ((int)big->trunk.size(), 6);
    for (int slice = 0; slice < 2; ++slice) {
        const long long first = slice * 64, n = slice == 0 ? 64 : 32;
        const HeadLaunch& qa = big->trunk[(size_t)slice * 3];
        const HeadLaunch& gm = big->trunk[(size_t)slice * 3 + 1];
        const HeadLaunch& ct = big->trunk[(size_t)slice * 3 + 2];
        CHECK_EQ(qa.op, std::string("had_quant_act_i8g"));
        CHECK_EQ(gm.op, std::string("gemm_nt_q"));
        CHECK_EQ(ct.op, std::string("cast"));
        CHECK_EQ(qa.n, n);
        CHECK_EQ(gm.n, n);
        CHECK_EQ(ct.n, n);
        CHECK_EQ(qa.off_in, first * D);       /* logit_input rows [first, first + n) */
        CHECK_EQ(qa.rows_in, n);
        CHECK_EQ(qa.off_out, 0LL);            /* head_q8: 64-row per-slice scratch reused from row 0 */
        CHECK_EQ(gm.off_in, 0LL);             /* head_q8 */
        CHECK_EQ(gm.off_out, 0LL);            /* head_bf16: 64-row per-slice scratch reused from row 0 */
        CHECK_EQ(gm.rows_out, n);
        CHECK_EQ(ct.off_in, 0LL);             /* head_bf16 */
        CHECK_EQ(ct.off_out, first * V);      /* logits */
        CHECK_EQ(ct.rows_out, n);
    }
    /* the drafter's query pass: 80 rows, 64 then 16 */
    REQUIRE_EQ((int)big->drafter.size(), 6);
    for (int slice = 0; slice < 2; ++slice) {
        const long long first = slice * 64, n = slice == 0 ? 64 : 16;
        for (int k = 0; k < 3; ++k) CHECK_EQ(big->drafter[(size_t)slice * 3 + (size_t)k].n, n);
        CHECK_EQ(big->drafter[(size_t)slice * 3 + 1].off_out, 0LL);
        CHECK_EQ(big->drafter[(size_t)slice * 3 + 2].off_out, first * V);
    }
    /* Scratch buffers are capped to one slice (64 rows) and the slice loop's input + quant buffers
     * stay live through the cast op so the arena packer cannot alias logit_input with head_bf16 or
     * logits across slices. */
    {
        const RecBuf* hq = find_b(big->b, "head_q8");
        const RecBuf* hs = find_b(big->b, "head_s8");
        const RecBuf* hb = find_b(big->b, "head_bf16");
        const RecBuf* li = find_b(big->b, "logit_input");
        REQUIRE(hq && hs && hb && li);
        CHECK_EQ(hq->d.shape[0], 64LL);
        CHECK_EQ(hs->d.shape[0], 64LL);
        CHECK_EQ(hb->d.shape[0], 64LL);
        const auto& m = *deepseek41::models[0];
        REQUIRE(m.head_cast > 0 && (size_t)m.head_cast <= big->b.ops.size());
        const auto& rd = big->b.ops[(size_t)m.head_cast - 1].reads;
        CHECK(std::find(rd.begin(), rd.end(), m.logit_input) != rd.end());
        CHECK(std::find(rd.begin(), rd.end(), m.head_q8) != rd.end());
        CHECK(std::find(rd.begin(), rd.end(), m.head_s8) != rd.end());
    }

    /* 48 rows (8 seqs x 6; drafter 8 x 5 = 40), and exactly 64 (16 seqs x 4; drafter 48): no extra
     * launch, one of each on the whole buffers (offset 0, the rows the step has) as before. */
    for (int seqs : { 8, 16 }) {
        const int block = seqs == 8 ? 5 : 3;
        const auto h = declare_head(&iq8r, seqs, block, 256, block + 1, true);
        REQUIRE_EQ(h->rc, RAD_OK);
        const long long rows = (long long)seqs * (block + 1), drows = (long long)seqs * block;
        CHECK_EQ(h->head_ops, 6);
        CHECK_EQ(h->head_ops_over_cap, 0);
        CHECK_EQ(h->max_head_m, (long long)std::min<long long>(rows, 64));
        CHECK_EQ(h->issued_quant, 1);
        CHECK_EQ(h->issued_head_q, 1);
        CHECK_EQ(h->issued_cast, 1);
        REQUIRE_EQ((int)h->trunk.size(), 3);
        REQUIRE_EQ((int)h->drafter.size(), 3);
        for (int k = 0; k < 3; ++k) {
            CHECK_EQ(h->trunk[(size_t)k].n, rows);
            CHECK_EQ(h->trunk[(size_t)k].off_in, 0LL);
            CHECK_EQ(h->trunk[(size_t)k].off_out, 0LL);
            CHECK_EQ(h->drafter[(size_t)k].n, drows);
            CHECK_EQ(h->drafter[(size_t)k].off_in, 0LL);
            CHECK_EQ(h->drafter[(size_t)k].off_out, 0LL);
        }
        CHECK_EQ(h->trunk[0].rows_in, rows);
        CHECK_EQ(h->trunk[2].rows_out, rows);
    }
    (void)S;
}

/* ==================================================================== compact prefill */
TEST(ds41_ced_compact_range_and_margin_cover_every_need_position) {
    SpeedEnv env;
    Ds41Meta dm(2, false, false, 4);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_tok = 4096;
    REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &build), RAD_OK);
    const deepseek41::Model* m = deepseek41::models[0].get();
    REQUIRE(m != nullptr);
    CHECK_EQ(deepseek41::ced_skip_layer(m->c), 1);
    const int64_t M = deepseek41::ced_compact_margin(m->c, 1), w = m->c.window;
    CHECK_EQ(M, (int64_t)384);

    RadBatch chunk = prefill_chunk(1024, 0);
    CHECK_EQ(deepseek41::ced_compact_range(m->c, &chunk).rn, M);
    CHECK(deepseek41::ced_plan(*m, chunk, nullptr).path == deepseek41::CedPath::Full);

    const auto win = [&](int64_t T, int64_t n_ahead, int64_t ckpt_next) {
        RadBatch x = prefill_chunk(T, n_ahead);
        x.ckpt_next = ckpt_next;
        return deepseek41::ced_compact_range(m->c, &x);
    };
    deepseek41::CedWindow v = win(1024, 0, -1);
    CHECK_EQ(v.r0, 1024 - M);
    CHECK_EQ(v.rn, M);
    CHECK_EQ(win(1024, M, -1).rn, (int64_t)0);
    v = win(1024, 1000, 0);
    CHECK_EQ(v.r0, 1024 - (M + w - 1));
    CHECK_EQ(v.rn, M + w - 1);

    deepseek41::Cfg c40{};
    c40.n_layer = 40;
    c40.window = 128;
    CHECK_EQ(deepseek41::ced_compact_margin(c40, 20), (int64_t)2560);
}

/* Regression test for the three bugs that broke partial ranges in pearce/ds41-compact-prefill:
 *   1. lower layers (<= ccut, running on all T rows) must receive batch->positions (+0), never
 *      cpositions (batch->positions + cw0, which shifted positions and read past positions[T-1]);
 *   2. L.i_cand / L.i_topk prow must likewise use batch->positions + r0 below the cut and
 *      batch->positions + cw0 + r0 above the cut;
 *   3. upper-layer index_topk reading m.keep written by a lower candidate layer must slice m.keep
 *      at row offset cw0 + r0, never 0 + r0. */
TEST(ds41_ced_compact_step_keeps_lower_positions_in_bounds_and_offsets_upper_keep) {
    SpeedEnv env;
    env.set("RADIANCE_DS41_CED_MODE", "lab");
    Ds41Meta dm(2, false, false, 4);
    MetaKV mk(dm.meta);
    /* Layer 0 has ratio 0 (dense/window); layer 1 is the ratio-2 KV/index source (the cut) and
     * writes candidate blocks (cand=1), while layers 2..3 above the cut read layer 1's index
     * cache and slice m.keep! */
    mk.set("deepseek41.attention.indexer.source_layers", "1,2,3");
    mk.set("deepseek41.attention.indexer.candidate_source_layer", "1");
    mk.set("deepseek41.attention.indexer.candidate_block_size", "4");
    mk.set("deepseek41.attention.indexer.candidate_top_k_blocks", "8");

    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_tok = 1024;
    REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &build), RAD_OK);
    const deepseek41::Model* m = deepseek41::models[0].get();
    REQUIRE(m != nullptr);
    CHECK_EQ(deepseek41::ced_skip_layer(m->c), 1);
    REQUIRE(m->keep != 0);

    auto k = kit(b, {}, { 1024 }, 0);
    /* Surround positions[0..T) with T guard elements on each side inside the same allocation so
     * [pos_lo - T, pos_hi + T) catches shifted pointers without colliding with adjacent Kit vectors. */
    std::vector<int32_t> guarded_pos(3 * 1024, -1);
    std::copy(k->pos.begin(), k->pos.end(), guarded_pos.begin() + 1024);
    k->b.positions = guarded_pos.data() + 1024;
    k->b.ckpt_next = -1;

    const auto plan = deepseek41::ced_plan(*m, k->b, &k->kv[m->win - 1]);
    REQUIRE(plan.path == deepseek41::CedPath::Compact);
    /* A loaded vision tower must not disable text-only prefill CED; per-batch flags still do. */
    {
        auto& lm = *deepseek41::models[0];
        const bool old_vl = lm.vl;
        const bool old_vis = lm.vis.on;
        lm.vl = true;
        lm.vis.on = true;
        CHECK(deepseek41::ced_plan(lm, k->b, &k->kv[m->win - 1]).path ==
              deepseek41::CedPath::Compact);
        k->b.n_mm_rows = 1;
        auto p_mm = deepseek41::ced_plan(lm, k->b, &k->kv[m->win - 1]);
        CHECK(p_mm.path == deepseek41::CedPath::Full &&
              !std::strcmp(p_mm.fallback, "multimodal"));
        k->b.n_mm_rows = 0;
        lm.vl = old_vl;
        lm.vis.on = old_vis;
    }
    const auto w = plan.rows;
    const int64_t T = 1024, N = w.rn, cw0 = w.r0;
    CHECK_EQ(cw0, (int64_t)640);
    CHECK_EQ(N, (int64_t)384);
    const auto on = run_passes(b, deepseek41::step, { k.get() }, 0, 1);
    REQUIRE_EQ(on.size(), (size_t)1);
    REQUIRE(steps_ok(on));

    const int32_t* pos_lo = k->b.positions;
    const int32_t* pos_hi = k->b.positions + T;
    int lower_pos = 0, upper_pos = 0, upper_keep = 0, lower_keep = 0;
    for (const auto& is : on[0]->issues) {
        const RecOp* ro = b.op_of(is.op);
        REQUIRE(ro != nullptr);
        for (const RadOperand& o : is.opd) {
            if (o.kind == RAD_OPK_RAW && o.raw != nullptr) {
                const auto* p = static_cast<const int32_t*>(o.raw);
                /* Any raw operand pointing near k->pos must stay strictly inside [pos_lo, pos_hi]. */
                if (p >= pos_lo - T && p < pos_hi + T) {
                    CHECK(p >= pos_lo);
                    CHECK(p + o.rows <= pos_hi);
                    if (is.n == T) {
                        CHECK_EQ(p, pos_lo);
                        ++lower_pos;
                    } else if (is.n == N && ro->op != "index_topk" &&
                               ro->op != "index_candidates" && ro->op != "index_score") {
                        CHECK_EQ(p, pos_lo + cw0);
                        ++upper_pos;
                    }
                }
            }
            if (ro->op == "index_topk" && o.kind == RAD_OPK_BUF && o.handle == m->keep) {
                if (o.offset >= cw0 * m->kwords) ++upper_keep;
                else ++lower_keep;
            }
        }
    }
    CHECK(lower_pos > 0);
    CHECK(upper_pos > 0);
    CHECK(upper_keep > 0);
    CHECK_EQ(lower_keep, 0);   /* only layers 2..3 (> cand=1, above cut=1) read m.keep */
}

namespace {
/* The fake's default table has only 16 blocks. Give each group its real
 * capacity and the window its retained-prefix mirror and 16-row blocks. */
std::unique_ptr<Kit> ced_prefill(const RadBuilder& b, const deepseek41::Model& m, int t, int prefix = 0) {
    auto k = kit(b, {}, {t}, prefix);
    k->table.resize(t + prefix);
    for (auto& group : k->kv) {
        group.block_table = k->table.data();
        group.block_table_pitch = t + prefix;
        group.seqused_h = k->used.data();
    }
    auto& w = k->kv[m.win - 1];
    w.block_size = 16;
    w.block_table_pitch = (t + prefix + 15) / 16;
    return k;
}

int ced_issues(const RadCtx& x, rad_op op, int64_t n) {
    return (int)std::count_if(x.issues.begin(), x.issues.end(),
                             [&](const RecIssue& i) { return i.op == op && i.n == n; });
}
}  /* namespace */

TEST(ds41_ced_vision_tower_uses_the_current_batch) {
    SpeedEnv env;
    env.set("RADIANCE_DS41_CED_MODE", "replay");
    env.set("RADIANCE_DS41_TRACE", "1");
    Ds41Meta dm(1, true, false, 4, true);
    MetaKV mk(dm.meta);
    mk.set("deepseek41.attention.kv_source_layers", "1,2")
      .set("deepseek41.attention.indexer.source_layers", "1,2")
      .set("vision_config.num_attention_heads", "16")
      .set("vision_config.intermediate_size", "2816")
      .set("vision_config.num_hidden_layers", "2")
      .set("vision_config.patch_size", "14")
      .set("vision_config.downsample_ratio", "3")
      .set("vision_config.rope_theta", "10000");
    auto c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = 2048;
    c.max_enc_patches = 81;
    RadBuilder b;
    b.kv_block = 1;
    ds41_encs(b);
    REQUIRE_OK(deepseek41::declare(&b, mk.meta(), &c));
    const auto& m = *deepseek41::models[0];
    REQUIRE(m.vl && m.vis.on && m.mrows.op);
    auto k = ced_prefill(b, m, 2048);
    const auto& w = k->kv[m.win - 1];
    auto& q = k->b;
    const auto media = [&] {
        const auto p = deepseek41::ced_plan(m, q, &w);
        CHECK(p.path == deepseek41::CedPath::Full && !std::strcmp(p.fallback, "multimodal"));
    };
    for (int enc : {RAD_MM_IMAGE, RAD_MM_AUDIO, RAD_MM_VIDEO}) {
        q.enc = enc; media(); q.enc = 0;
    }
    q.enc_n_patch = 9; media(); q.enc_n_patch = 0;
    q.rope_mixed = 1; media(); q.rope_mixed = 0;
    q.n_bidi = 1; media(); q.n_bidi = 0;
    q.mm_cu = q.cu_seqlens; media(); q.mm_cu = nullptr;
    q.n_mm_aux = 1;
    q.mm_aux[0] = q.token_ids; media(); q.mm_aux[0] = nullptr;
    q.rope_pos = q.positions;   /* allocated even on a text-only pass */
    const RadBatch text = q;
    std::vector<int32_t> mask(2048);
    mask[0] = 1;
    q.vl_mask = mask.data(); media();
    q.n_mm_rows = 1;
    q.mm_rows = q.positions;
    q.mm_embd = q.token_ids;
    const auto run = [&](bool image) {
        const auto log = stderr_of([&] {
            const auto steps = run_passes(b, deepseek41::step, {k.get()});
            CHECK(steps_ok(steps));
            CHECK_EQ(ced_issues(*steps[0], m.mrows.op, 1), image ? 1 : 0);
            CHECK_EQ(ced_issues(*steps[0], m.layers.back().attn, image ? 2048 : 256), 1);
            CHECK_EQ(steps[0]->copies.size(), image ? 0u : 1u);
            CHECK(m.layers.back().moe.vl_mask_ == q.vl_mask);
        });
        CHECK(log.find(image ? "path=full fallback=multimodal" : "path=replay fallback=none") != std::string::npos);
    };
    run(true);
    q = text;
    REQUIRE(deepseek41::ced_plan(m, q, &w).path == deepseek41::CedPath::Replay);
    run(false);
    q.n_mm_rows = 1; media();
}

/* A quantised output head needs the activation quantiser and a cast back to
 * FP32, including when the prefill cannot use the replay band. */
TEST(ds41_ced_quantised_head_returns_fp32_logits) {
    SpeedEnv env;
    env.set("RADIANCE_DS41_CED_MODE", "replay");
    Ds41Meta dm(1, false, false, 4);
    MetaKV mk(dm.meta);
    mk.set("deepseek41.attention.kv_source_layers", "1,2")
      .set("deepseek41.attention.indexer.source_layers", "1,2");
    auto c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = 2048;
    RadBuilder b;
    b.kv_block = 1;
    ds41_encs(b);
    b.encs.emplace_back("output.weight", ds41_head_iq8r());
    REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &c), RAD_OK);
    const auto& m = *deepseek41::models[0];
    REQUIRE(m.ced_cut == 2 && m.head_iq8r && m.head_qa && m.head_cast);
    REQUIRE(!m.tok && m.tail.empty());
    auto k = ced_prefill(b, m, 2048);
    int32_t checkpoint = 0;
    k->b.n_checkpoints = 1;
    k->b.checkpoint_tok = &checkpoint;
    for (bool replay : { false, true }) {
        checkpoint = replay ? 2047 : 1023;
        const auto passes = run_passes(b, deepseek41::step, { k.get() });
        REQUIRE(steps_ok(passes));
        const auto& ops = passes[0]->issues;
        REQUIRE(ops.size() >= 3);
        const auto& gemm = ops[ops.size() - 2];
        const auto& cast = ops.back();
        CHECK_EQ(ced_issues(*passes[0], m.layers.back().attn, replay ? 256 : 2048), 1);
        CHECK_EQ(ops[ops.size() - 3].op, m.head_qa);
        CHECK_EQ(gemm.op, m.head_op);
        CHECK_EQ(cast.op, m.head_cast);
        if (gemm.op != m.head_op || cast.op != m.head_cast) continue;
        REQUIRE_EQ(gemm.opd.size(), 7u);
        CHECK_EQ(gemm.opd[0].handle, m.head_q8);
        CHECK_EQ(gemm.opd[1].handle, m.head_s8);
        CHECK_EQ(gemm.opd[3].handle, m.wsc.at(m.head));
        CHECK_EQ(gemm.opd[4].handle, m.head_bf);
        REQUIRE_EQ(cast.opd.size(), 2u);
        CHECK_EQ(cast.opd[0].handle, m.head_bf);
        CHECK_EQ(cast.opd[1].handle, m.logits);
    }
}

/* A 6144-row encoder pass splits into two gathers, the 2048-row
 * decoder band into one. The cut reuses its selection in the band. */
TEST(ds41_ced_split_index_preserves_run_ownership_and_band_offsets) {
    SpeedEnv env;
    env.set("RADIANCE_DS41_CED_MODE", "replay");
    env.set("RADIANCE_DS41_SPLIT_INDEX", "1");
    Ds41Meta dm(1, false, false, 32);
    MetaKV mk(dm.meta);
    mk.m.n_expert = 16;
    mk.set("deepseek41.expert_count", "16")
      .set("deepseek41.attention.output_group_count", "4")
      .set("deepseek41.attention.kv_source_layers", "1,16")
      .set("deepseek41.attention.indexer.source_layers", "1,16,17")
      .set("deepseek41.attention.indexer.top_k", "512")
      .set("deepseek41.attention.indexer.candidate_source_layer", "1")
      .set("deepseek41.attention.indexer.candidate_block_size", "64")
      .set("deepseek41.attention.indexer.candidate_top_k_blocks", "8");
    for (int rank = 0; rank < 4; ++rank) {
        auto c = ds41_ctx(RAD_BF16, rank, 4);
        c.max_tok = 6144;
        c.max_ctx = 262144;
        RadBuilder b;
        b.kv_block = 1;
        ds41_encs(b);
        REQUIRE_EQ(deepseek41::declare(&b, mk.meta(), &c), RAD_OK);
        const auto& m = *deepseek41::models[rank];
        REQUIRE(m.ced_cut == 16 && m.irows == 256);
        auto k = ced_prefill(b, m, 6144);
        auto& w = k->kv[m.win - 1];
        const auto plan = deepseek41::ced_plan(m, k->b, &w);
        REQUIRE(plan.path == deepseek41::CedPath::Replay);
        REQUIRE_EQ(plan.rows.r0, 4096);
        const auto steps = run_passes(b, deepseek41::step, { k.get() }, rank, 4);
        REQUIRE(steps_ok(steps));
        CHECK(!m.layers[1].i_join);
        CHECK_EQ(std::count_if(steps[0]->issues.begin(), steps[0]->issues.end(),
                               [&](const RecIssue& i) { return i.op == m.layers[1].i_cand; }), 24);
        for (int l : { 16, 17 }) {
            const auto& L = m.layers[l];
            REQUIRE(L.i_join && L.i_score);
            const int start = l == 16 ? 0 : 4096, part = l == 16 ? 768 : 512;
            const int passes = l == 16 ? 2 : 1;
            int scores = 0, joins = 0, selected = 0;
            for (const auto& i : steps[0]->issues) {
                if (i.op == L.i_join) {
                    CHECK_EQ(i.n, part * 512);
                    CHECK_EQ(i.opd[1].offset, (start + joins * 4 * part) * 512);
                    CHECK_EQ(scores * 256, (joins + 1) * part);
                    ++joins;
                }
                const int row = selected % part, base = (joins * 4 + rank) * part;
                if (std::find(L.i_runs.begin(), L.i_runs.end(), i.op) != L.i_runs.end()) {
                    REQUIRE((base + row) / 256 < (int)L.i_runs.size());
                    CHECK_EQ(i.op, L.i_runs[(base + row) / 256]);
                    ++scores;
                }
                if (i.op == L.i_topk) {
                    REQUIRE_EQ(i.opd.size(), 4u);
                    CHECK_EQ(i.opd[1].offset, (start + base + row) * m.kwords);
                    CHECK_EQ(i.opd[2].raw, k->b.positions + start + base + row);
                    CHECK_EQ(i.opd.back().handle, m.sel_part);
                    selected += (int)i.n;
                    CHECK_EQ(i.opd.back().offset, row * 512);
                }
            }
            CHECK_EQ(scores, passes * part / 256);
            CHECK_EQ(joins, passes);
            CHECK_EQ(selected, passes * part);
        }
    }
}

/* Exercise the real 40-layer cut and split-index geometry on the recording builder. */
TEST(ds41_ced_modes_share_the_trunk_and_replay_only_the_band) {
    SpeedEnv env;
    Ds41Meta dm(1, false, true, 40, true, 1, 5);
    MetaKV mk(dm.meta);
    mk.m.n_expert = 16;
    mk.set("deepseek41.expert_count", "16")
      .set("deepseek41.attention.output_group_count", "4")
      .set("deepseek41.attention.q_lora_rank", "128")
      .set("deepseek41.attention.kv_source_layers", "1,20")
      .set("deepseek41.attention.indexer.source_layers", "1,20,21")
      .set("deepseek41.attention.indexer.top_k", "512")
      .set("deepseek41.attention.indexer.candidate_source_layer", "1")
      .set("deepseek41.attention.indexer.candidate_block_size", "64")
      .set("deepseek41.attention.indexer.candidate_top_k_blocks", "8")
      .set("deepseek41.ple.layers", "1,14")
      .set("deepseek41.ple.head_vocab_sizes", "16,16,16,16,16,16,16,16")
      .set("deepseek41.dspark.target_layers", "14,20,36");
    constexpr int T = 6144, R0 = 3568, tail = 2576;
    auto c = ds41_ctx(RAD_F8E4M3, 0, 4);
    c.max_tok = T;
    c.max_ctx = 262144;
    c.max_spec = 5;
    /* Compare decode within one rank and split setting (the split buffer shifts ahead_buf ids). */
    uint64_t decode[4][2]{};
    for (int rank = 0; rank < 4; ++rank) for (bool split : { false, true })
    for (const char* mode : { "stock", "lab", "replay" }) {
        c.rank = rank;
        env.set("RADIANCE_DS41_CED_MODE", mode);
        env.set("RADIANCE_DS41_SPLIT_INDEX", split ? "1" : "0");
        env.set("RADIANCE_DS41_TRACE", split ? "1" : "0");
        env.set("RADIANCE_ENGRAM_STATS", "0");
        RadBuilder b;
        b.kv_block = 1;
        ds41_encs(b);
        /* Full scoring can reuse the compressor and index quantisers. Re-entry cannot. */
        RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        rad_enc_copy_str(i8h.transform, "fwht128");
        for (const char* name : { "blk.20.attn_q_a.weight", "blk.20.attn_kv.weight",
                                  "blk.20.attn_compressor_kv.weight", "blk.20.attn_q_b.weight",
                                  "blk.20.indexer.attn_q_b.weight" })
            b.encs.push_back({ name, i8h });
        REQUIRE_OK(deepseek41::declare(&b, mk.meta(), &c));
        const auto& m = *deepseek41::models[rank];
        const auto& cut = m.layers[20];
        REQUIRE(m.dsp.on && cut.pcn_a);
        auto dec = kit(b, { 1 }, {});
        const auto ds = run_passes(b, deepseek41::step, { dec.get() }, rank, 4);
        REQUIRE(steps_ok(ds));
        const auto hash = issue_hash(b, ds, { dec.get() });
        if (!std::strcmp(mode, "stock")) decode[rank][split] = hash;
        CHECK_EQ(hash, decode[rank][split]);
        CHECK(deepseek41::pass_key(ds[0].get(), &dec->b, nullptr) != 0);

        auto k = kit(b, {}, { T });
        k->b.ckpt_next = -1;
        k->table.resize(T + 128);
        for (auto& group : k->kv) {
            group.block_table = k->table.data();
            group.block_table_pitch = T + 128;
            group.seqused_h = k->used.data();
        }
        auto& w = k->kv[m.win - 1];
        w.block_size = 16;
        w.block_table_pitch = (T + 128) / 16;
        const auto plan = deepseek41::ced_plan(m, k->b, &w);
        const bool replay = !std::strcmp(mode, "replay"), lab = !std::strcmp(mode, "lab");
        CHECK(plan.path == (replay ? deepseek41::CedPath::Replay : lab ? deepseek41::CedPath::Compact
                                                                    : deepseek41::CedPath::Full));
        auto ctx = context_pass(b, *k);
        RadCtx x{};
        x.b = &b;
        x.batch = &k->b;
        x.rank = rank;
        x.world = 4;
        x.capture_copies = true;
        CHECK_EQ(deepseek41::pass_key(&x, &k->b, nullptr), 0u);
        const auto trace = stderr_of([&] { deepseek41::step(&x, &k->b); });
        REQUIRE(x.step_fail.empty());
        if (split && rank == 0) {
            CHECK_EQ(std::count(trace.begin(), trace.end(), '\n'), 1);
            CHECK(trace.find(std::string("deepseek41: ced_trace mode=") + mode + " path=" +
                             (replay ? "replay" : lab ? "compact" : "full")) == 0);
        } else CHECK(trace.empty());
        const auto count = [&](rad_op op, int64_t n) {
            return std::count_if(x.issues.begin(), x.issues.end(),
                                 [&](const RecIssue& i) { return i.op == op && i.n == n; });
        };
        CHECK_EQ(count(cut.i_join, 768 * 512), split ? 2 : 0);
        CHECK_EQ(count(cut.i_topk, 256), split ? 6 : 24);
        CHECK_EQ(count(cut.kv_st, T), 1);
        CHECK_EQ(count(cut.k_st, T), 1);
        CHECK_EQ(count(cut.l_st, T), 1);
        CHECK_EQ(count(cut.c_gemm, T), 1);
        CHECK_EQ(count(m.layers[1].e_gate_op, T), 1);
        CHECK_EQ(count(m.layers[14].e_gate_op, T), 1);
        for (const auto& L : m.layers) {
            const int64_t rows = L.l < 20 || (L.l == 20 && !replay) ? T : plan.rows.rn;
            CHECK_EQ(count(L.attn, rows), 1);
            CHECK_EQ(count(L.mix_f, rows), 1);
        }
        const auto context = run_passes(b, deepseek41::step, { ctx.get() }, rank, 4);
        REQUIRE(steps_ok(context));
        CHECK_LINT(b, &x, context[0].get());
        CHECK_EQ(m.dsp.last_tap_r0, T - 160);
        CHECK_EQ(m.dsp.last_tap_rn, 160);
        for (const auto& i : context[0]->issues)
            if (i.op == m.dsp.c_fc) {
                CHECK_EQ(i.n, 160);
                CHECK_EQ(i.opd[0].offset, 0);
            }
        if (!replay) continue;
        REQUIRE_EQ(m.ced_min, 2565);
        REQUIRE_EQ(plan.rows.r0, R0);
        REQUIRE_EQ(plan.rows.rn, tail);
        CHECK_EQ(plan.wskip, 223);
        auto overlap = k->b;
        overlap.n_tok = 5140;   /* aligned R0 = 2560, tail = 2580 */
        CHECK(!std::strcmp(deepseek41::ced_plan(m, overlap, &w).fallback, "overlap"));
        if (split && rank == 0)
            CHECK(trace.find("fallback=none T=6144 R0=3568 rn=2576 wskip=223 n_ahead=0 "
                             "ckpt_next=-1 n_ckpt=0 ckpt_cut=0 split_idx_runs=24\n") != std::string::npos);
        CHECK_EQ(count(cut.kv_st, tail), 0);
        CHECK_EQ(count(cut.q_b, T), 0);
        CHECK_EQ(count(cut.q_b, tail), 1);
        REQUIRE(m.qops.count(cut.q_a) && m.qops.count(cut.q_b));
        CHECK_EQ(count(m.qops.at(cut.q_a).op, tail), 1);
        CHECK_EQ(count(cut.qb_f ? cut.qb_f : m.qops.at(cut.q_b).op, tail), 1);
        CHECK_EQ(count(m.ced_cn_a, tail), 1);
        CHECK_EQ(count(m.ced_h_in, tail), 1);
        CHECK_EQ(count(m.ced_p_in, tail), 1);
        CHECK_EQ(count(m.ced_h_out, tail), 1);
        REQUIRE_EQ(x.copy_data.size(), 1u);
        const int32_t bounds[] = { 0, tail, tail };
        REQUIRE_EQ(x.copy_data[0].data.size(), sizeof(bounds));
        CHECK(!std::memcmp(x.copy_data[0].data.data(), bounds, sizeof(bounds)));
        const auto* cu = (const int32_t*)rad_buf_ptr(&x, m.ced_bounds);
        for (const auto& i : x.issues) {
            if (i.op == cut.attn || i.op == m.layers[21].attn) {
                CHECK(i.opd[2].raw == w.block_table + 223);
                CHECK(i.opd[3].raw == cu + 2);
                CHECK_EQ(i.opd[6].offset, R0 * m.c.itopk);
                CHECK(i.opd[7].raw == k->b.positions + R0);
                CHECK(i.opd[8].raw == cu);
            }
            if (i.op == m.layers[21].kv_st) CHECK(i.opd[2].raw == w.slot_mapping + R0);
            if (i.op == m.layers[21].i_topk) CHECK(i.opd[1].offset >= R0 * m.kwords);
            if (i.op == m.ced_h_out) CHECK_EQ(i.opd[1].offset, R0 * m.c.n_embd);
            if (i.op == cut.tap || i.op == m.layers[36].tap) {
                CHECK_EQ(i.n, 160);
                CHECK_EQ(i.opd[0].offset, (tail - 160) * m.c.hc * m.c.n_embd);
                CHECK(i.opd[1].offset < 3 * m.c.n_embd);
            }
        }
        CHECK_EQ(count(m.layers[36].tap, 160), 1);
    }
}

TEST(ds41_ced_replay_gates_and_resumed_window) {
    SpeedEnv env;
    env.set("RADIANCE_DS41_CED_MODE", "replay");
    env.set("RADIANCE_ENGRAM_STATS", "1");
    Ds41Meta dm(1, false, true, 4, true, 1, 5);
    MetaKV mk(dm.meta);
    mk.set("deepseek41.attention.kv_source_layers", "1,2")
      .set("deepseek41.attention.indexer.source_layers", "1,2");
    RadBuilder b;
    b.kv_block = 1;
    ds41_encs(b);
    auto c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = 2048;
    c.max_spec = 5;
    REQUIRE_OK(deepseek41::declare(&b, mk.meta(), &c));
    const auto& m = *deepseek41::models[0];
    auto cfg = m.c;
    CHECK(!deepseek41::ced_replay_shape(cfg, 1));
    cfg.ratio[3] = 2;
    CHECK(!deepseek41::ced_replay_shape(cfg, 2));
    cfg.ratio[3] = 1;
    cfg.ple.push_back(2);
    CHECK(!deepseek41::ced_replay_shape(cfg, 2));
    env.set("RADIANCE_DS41_CED_MODE", "stock");
    RadBuilder small;
    small.kv_block = 1;
    ds41_encs(small);
    c.shape_probe = 1;
    c.max_tok = 256;
    REQUIRE_OK(deepseek41::declare(&small, mk.meta(), &c));
    CHECK_EQ(ops_differing(b, small, 256), 0);

    auto k = kit(b, {}, { 2048 }, 128);
    k->table.resize(2176);
    for (auto& group : k->kv) group.block_table = k->table.data();
    auto& w = k->kv[m.win - 1];
    w.block_size = 16;
    w.block_table_pitch = 136;
    w.seqused_h = k->used.data();
    auto& q = k->b;
    const auto plan = [&] { return deepseek41::ced_plan(m, q, &w); };
    const auto full = [&] { return plan().path == deepseek41::CedPath::Full; };
    REQUIRE(plan().path == deepseek41::CedPath::Replay);
    CHECK_EQ(plan().rows.r0, 1776);
    CHECK_EQ(plan().wskip, 119);   /* 128 retained rows before this chunk */
    --w.block_table_pitch; CHECK(full()); ++w.block_table_pitch;
    ++k->used[0]; CHECK(full()); --k->used[0];
    w.seqused_h = nullptr; CHECK(full()); w.seqused_h = k->used.data();
    w.slot_mapping = nullptr; CHECK(full()); w.slot_mapping = k->slot.data();
    q.phase = RAD_PHASE_MIXED; CHECK(full()); q.phase = RAD_PHASE_PREFILL;
    q.n_seq = 2; CHECK(full()); q.n_seq = 1;
    q.n_spec = 1; CHECK(full()); q.n_spec = 0;
    q.n_tok_decode = 1; CHECK(full()); q.n_tok_decode = 0;
    q.n_out = 2; CHECK(full()); q.n_out = 1;
    q.control_vector = 1; CHECK(full()); q.control_vector = 0;
    q.n_mm_rows = 1; CHECK(full()); q.n_mm_rows = 0;
    q.n_checkpoints = 2; CHECK(full()); q.n_checkpoints = 0;
    q.ckpt_cu = q.cu_seqlens; CHECK(full()); q.ckpt_cu = nullptr;
    q.n_tok = 1024; CHECK(full()); q.n_tok = 2048;
    const auto check_step = [&](const char* path, int64_t n) {
        const auto trace = stderr_of([&] {
            const auto steps = run_passes(b, deepseek41::step, { k.get() });
            CHECK(steps_ok(steps));
            for (const auto& i : steps[0]->issues)
                if (i.op == m.layers.back().attn) CHECK_EQ(i.n, n);
        });
        CHECK(trace.find(std::string("deepseek41: ced_trace mode=replay path=") + path) == 0);
    };
    k->out[0] = 1775;
    check_step("full fallback=output_row", 2048);
    k->out[0] = 1776;   /* first warm-up row in the band */
    check_step("full fallback=output_row", 2048);
    k->out[0] = 2047;
    check_step("replay fallback=none", 272);
    q.n_out = 0;
    q.n_checkpoints = 1;
    check_step("replay fallback=none", 272);
    int32_t ck[] = {0, 1024, 2048};
    q.ckpt_cut = 1024;
    q.ckpt_cu = ck;
    check_step("full fallback=ckpt_cut", 2048);
    CHECK_EQ(m.dsp.last_tap_rn, 2048);
}

/* Under --draft-suffix on --draft-suffix-max 16, max_spec widens to 16 while DSpark's trained
 * block stays 5: declare() accepts max_spec >= block, declares RadDrafterDecl at depth=5/block=5,
 * sizes trunk verify/context rings for 1 + 16 = 17 rows per sequence, and refuses max_spec < 5. */
TEST(ds41_dspark_declares_and_steps_inside_a_16_token_suffix_verify_window) {
    Ds41Meta dm(2, false, true, 3, false, 1, /*block=*/5);
    MetaKV mk(dm.meta);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    b.encs.push_back({ "output.weight", ds41_head_iq8r() });
    RadBuildCtx c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = 256;
    c.max_seqs = 4;
    c.max_spec = 4;   /* below dspark.block_size=5: still refused */
    c.draft_coupling = 1;
    {
        RadBuilder bad;
        bad.kv_block = 2;
        ds41_encs(bad);
        int rc = RAD_OK;
        (void)stderr_of([&] { rc = deepseek41::declare(&bad, mk.meta(), &c); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    }

    c.max_spec = 16;   /* --draft-suffix-max 16 verify window */
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &c); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);
    CHECK_EQ(b.drafter.kind, RAD_DRAFT_BLOCK);
    CHECK_EQ(b.drafter.depth, 5);
    CHECK_EQ(b.drafter.block, (int64_t)5);
    const auto& m = *deepseek41::models[0];
    CHECK_EQ(m.g.max_spec, (int64_t)16);
    CHECK_EQ(m.g.max_logit_rows, (int64_t)68);   /* 4 seqs * (16 + 1) */
    CHECK_EQ(m.dsp.Q, (int64_t)20);              /* 4 seqs * 5 query block */

    /* A 17-row suffix verify step followed by its 17-row context pass and 5-row query pass. */
    auto ver = kit(b, { 17 }, {}, 17);
    auto dctx = context_pass(b, *ver);
    auto dqry = query_pass(b, 1, 5, 5);
    const auto steps = run_passes(b, deepseek41::step, { ver.get(), dctx.get(), dqry.get() }, 0, 1);
    CHECK(steps_ok(steps));
}

namespace {
struct RouteRun {
    RadBuilder b;
    rad::arch::GlmRouter router;
    RadBatch batch{};
    RadCtx ctx;
    int rc;
    RouteRun(int rank, int rows, int world = 4, int experts = 384, int top_k = 6,
             int n_embd = 5120, const char* score = "sqrtsoftplus") {
        using namespace rad::arch;
        Names nm("");
        Geom g{};
        g.world = world;
        g.rank = rank;
        g.wire_exact = 1;
        g.n_embd = n_embd;
        g.max_tok = rows;
        GlmRouter::Config cfg{};
        cfg.score = score;
        cfg.experts = experts;
        cfg.top_k = top_k;
        cfg.rows = rows;
        GlmRouter::Wire w{};
        w.input = decl_b(&b, "input", RAD_BF16, { rows, n_embd });
        w.logits = decl_b(&b, "logits", RAD_F32, { rows, experts });
        w.ids = decl_b(&b, "ids", RAD_I32, { rows, top_k });
        w.weights = decl_b(&b, "weights", RAD_F32, { rows, top_k });
        rc = router.declare(&b, nm, g, 3, "router", cfg, w,
                            { "blk.3.ffn_gate_inp.weight", "blk.3.exp_probs_b.bias" });
        batch.phase = RAD_PHASE_PREFILL;
        batch.n_seq = 1;
        batch.n_tok = rows;
        ctx.b = &b;
        ctx.batch = &batch;
        ctx.world = world;
        ctx.rank = rank;
    }
};
} // namespace

TEST(glm_router_row_split_declares_across_worlds_and_geometries) {
    /* General across rank counts and router geometries: any world >= 2 with 2 * top_k < experts. */
    for (const int world : { 2, 3, 4, 6, 8 }) {
        for (int rows : { 1, 64, 256, 1024, 4096, 8192 }) {
            RouteRun run(world - 1, rows, world, 384, 6, 5120, "sqrtsoftplus");
            REQUIRE_EQ(run.rc, RAD_OK);
            const auto& r = run.router;
            REQUIRE(r.gather_ids && r.gather_weights);
            const int pitch = std::min(rows, (int)rad::arch::GlmRouter::row_pitch(rows, world));
            CHECK_EQ(run.b.bufs[r.row_ids - 1].d.shape[0], (int64_t)pitch * world);
            CHECK_EQ(run.b.bufs[r.row_ids - 1].d.shape[1], (int64_t)6);
            CHECK_EQ(run.b.bufs[r.row_weights - 1].d.shape[0], (int64_t)pitch * world);
            CHECK_EQ(run.b.bufs[r.row_weights - 1].d.shape[1], (int64_t)6);
            for (const auto op : { r.gather_ids, r.gather_weights }) {
                const auto* p = param(run.b.op_of(op), "numel");
                REQUIRE(p);
                CHECK_EQ(p->ihi, (int64_t)pitch * 6);
                const auto* wp = param(run.b.op_of(op), "world_size");
                REQUIRE(wp);
                CHECK_EQ(wp->ival, (int64_t)world);
            }
        }
    }
    /* Non-DeepSeek geometry (sigmoid router, 288 experts, top_k 8, hidden 4096) also declares. */
    {
        RouteRun glm(0, 4096, 4, 288, 8, 4096, nullptr);
        REQUIRE_EQ(glm.rc, RAD_OK);
        CHECK(glm.router.gather_ids && glm.router.gather_weights);
    }
    /* Single rank or tiny expert pool where gathering 2*top_k does not beat logits stays off. */
    CHECK(!RouteRun(0, 8192, 1, 384, 6).router.gather_ids);
    CHECK(!RouteRun(0, 8192, 4, 12, 6).router.gather_ids);
}

TEST(glm_router_row_split_joins_selected_rows_in_rank_order) {
    using rad::arch::GlmRouter;
    for (const int world : { 2, 3, 4, 6, 8 }) {
        for (int n : { 1024, 1025, 1536, 4097, 8192 }) {
            const int64_t pitch = GlmRouter::row_pitch(n, world);
            REQUIRE(pitch % 8 == 0 && pitch * world >= n);
            int64_t next = 0;
            for (int rank = 0; rank < world; ++rank) {
                RouteRun run(rank, 8192, world, 384, 6, 5120, "sqrtsoftplus");
                REQUIRE_EQ(run.rc, RAD_OK);
                run.batch.n_tok = n;
                const auto& r = run.router;
                r.step(&run.ctx, 0, n);
                const auto& issued = run.ctx.issues;
                const int64_t count = std::max<int64_t>(0, std::min(pitch, (int64_t)n - next));
                REQUIRE(count > 0);
                REQUIRE_EQ(issued.size(), count < pitch ? 8u : 6u);
                size_t pos = 0;
                if (count < pitch) {
                    CHECK_EQ(issued[pos].op, r.zero_ids);
                    CHECK_EQ(issued[pos].n, pitch);
                    CHECK_EQ(issued[pos + 1].op, r.zero_weights);
                    CHECK_EQ(issued[pos + 1].n, pitch);
                    pos += 2;
                }
                CHECK_EQ(issued[pos].op, r.op_project);
                CHECK_EQ(issued[pos].opd[0].offset, next * 5120);
                CHECK_EQ(issued[pos].opd[0].rows, count);
                CHECK_EQ(issued[pos + 1].op, r.op_select);
                CHECK_EQ(issued[pos + 1].n, count);
                CHECK_EQ(issued[pos + 2].op, r.gather_ids);
                CHECK_EQ(issued[pos + 2].n, pitch * 6);
                CHECK_EQ(issued[pos + 3].op, r.gather_weights);
                CHECK_EQ(issued[pos + 3].n, pitch * 6);
                CHECK_EQ(issued[pos + 4].op, r.copy_ids);
                CHECK_EQ(issued[pos + 4].n, (int64_t)n);
                CHECK_EQ(issued[pos + 5].op, r.copy_weights);
                CHECK_EQ(issued[pos + 5].n, (int64_t)n);
                next += count;
            }
            CHECK_EQ(next, (int64_t)n);
        }
    }
    /* Below threshold (1023 rows) or non-zero offset falls back to column-split/replicated path. */
    {
        RouteRun run(0, 8192, 4);
        REQUIRE_EQ(run.rc, RAD_OK);
        run.router.step(&run.ctx, 0, 512);
        for (const auto& is : run.ctx.issues) CHECK(is.op != run.router.gather_ids);
    }
    {
        RouteRun run(0, 8192, 4);
        REQUIRE_EQ(run.rc, RAD_OK);
        run.router.step(&run.ctx, 16, 1024, 16);
        for (const auto& is : run.ctx.issues) CHECK(is.op != run.router.gather_ids);
    }
}

/* dsp_context (draft_pass < 0) switches between tapping the trailing (window + 32) suffix and all
 * T rows when the preceding trunk chunk carried ckpt_cut > 0, while block_context's own ckpt_cut
 * stays 0. deepseek41::pass_key must return 0 (run live) on the full-chunk ckpt_cut tap and a
 * distinct nonzero key for the tail tap so PassTape never replays mismatched rows or aborts. */
TEST(ds41_dsp_context_pass_key_separates_ckpt_cut_and_tail_taps) {
    Ds41Meta dm(2, false, true, 3, false, 1, 3);
    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx c = ds41_ctx(RAD_BF16, 0, 1);
    c.max_tok = 512;
    c.max_spec = 3;
    c.draft_coupling = 1;
    REQUIRE_EQ(deepseek41::declare(&b, &dm.meta, &c), RAD_OK);
    auto& m = *deepseek41::models[0];
    REQUIRE(m.dsp.on);
    const int64_t keep = m.c.window + 32;
    const int64_t T = keep + 64;

    RadCtx ctx{};
    ctx.rank = 0;
    ctx.world = 1;
    RadBatch cb{};
    cb.phase = RAD_PHASE_DECODE;
    cb.draft_pass = -1;
    cb.n_seq = 1;
    cb.n_tok = T;
    cb.ckpt_cut = 0;

    /* Normal tail tap (trunk had ckpt_cut == 0): nonzero key mixing (T - keep, keep). */
    m.dsp.last_tap_T = T;
    m.dsp.last_tap_r0 = T - keep;
    m.dsp.last_tap_rn = keep;
    const uint64_t k_tail = deepseek41::pass_key(&ctx, &cb, nullptr);
    CHECK(k_tail != 0);

    /* Full-chunk tap (trunk had ckpt_cut > 0): must return 0 so PassTape runs dsp_context live. */
    m.dsp.last_tap_T = T;
    m.dsp.last_tap_r0 = 0;
    m.dsp.last_tap_rn = T;
    CHECK_EQ(deepseek41::pass_key(&ctx, &cb, nullptr), (uint64_t)0);

    /* Decode trunk/query passes remain recordable (nonzero). */
    RadBatch dec{};
    dec.phase = RAD_PHASE_DECODE;
    dec.draft_pass = 0;
    dec.n_seq = 1;
    dec.n_tok = 1;
    CHECK(deepseek41::pass_key(&ctx, &dec, nullptr) != 0);
}

/* At four ranks with fewer output groups than ranks (o_groups = 2, so ranks 2 and 3 are
 * attention-zero), every rank must declare ar_pcn_a and hand the MoE all-reduce to it identically
 * so the collective stays symmetric across all four ranks. */
TEST(ds41_tp4_attention_zero_ranks_declare_fused_ar_pcn_a) {
    Ds41Meta dm(2);
    /* Four ranks require an even count of whole experts per rank (16 / 4 = 4). */
    for (size_t i = 0; i < dm.k.size(); ++i)
        if (dm.k[i] == "deepseek41.expert_count") dm.v[i] = "16";
    dm.vp.clear();
    for (size_t i = 0; i < dm.v.size(); ++i) dm.vp.push_back(dm.v[i].c_str());
    dm.meta.kv_val = dm.vp.data();
    dm.meta.n_expert = 16;
    int ar_pcn_count[4] = {};
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, 4);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        const auto& m = *deepseek41::models[rank];
        CHECK_EQ(m.zero, rank >= 2);
        CHECK_EQ(m.layers[0].ar_pcn_a, (rad_op)0);
        CHECK(m.layers[1].ar_pcn_a != 0);
        CHECK(m.layers[2].ar_pcn_a != 0);
        CHECK(m.layers[0].moe.ar_out);
        CHECK(m.layers[1].moe.ar_out);
        for (const auto& o : b.ops)
            if (o.op == "ar_mhc_post_collapse_rmsnorm") ++ar_pcn_count[rank];
    }
    CHECK(ar_pcn_count[0] >= 2);
    CHECK_EQ(ar_pcn_count[1], ar_pcn_count[0]);
    CHECK_EQ(ar_pcn_count[2], ar_pcn_count[0]);
    CHECK_EQ(ar_pcn_count[3], ar_pcn_count[0]);
}

/* When DSpark and the vision tower are both present, the vision tower's layer movement groups
 * must start after every language layer and every DSpark draft stage. */
TEST(ds41_vision_groups_follow_dspark_stages) {
    Ds41Meta dm(2, false, /*dspark=*/true, /*n_layer=*/3, /*engram=*/false, /*stages=*/2);
    const std::pair<const char*, const char*> vkv[] = {
        { "vision_config.hidden_size", "1024" },
        { "vision_config.num_attention_heads", "16" },
        { "vision_config.intermediate_size", "2816" },
        { "vision_config.num_hidden_layers", "2" },
        { "vision_config.patch_size", "14" },
        { "vision_config.downsample_ratio", "3" },
        { "vision_config.rope_theta", "10000" },
    };
    for (const auto& e : vkv) { dm.k.push_back(e.first); dm.v.push_back(e.second); }
    dm.kp.clear();
    dm.vp.clear();
    for (size_t i = 0; i < dm.k.size(); ++i) {
        dm.kp.push_back(dm.k[i].c_str());
        dm.vp.push_back(dm.v[i].c_str());
    }
    dm.meta.n_kv = (int)dm.kp.size();
    dm.meta.kv_key = dm.kp.data();
    dm.meta.kv_val = dm.vp.data();

    RadBuilder b;
    b.kv_block = 2;
    ds41_encs(b);
    RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
    build.max_spec = 3;
    build.max_enc_patches = 81;
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
    if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
    REQUIRE_EQ(rc, RAD_OK);

    int vis_blk0_grp = -1;
    int vis_blk1_grp = -1;
    for (const auto& w : b.weights) {
        if (w.name == "v.blk.0.qkv.weight") vis_blk0_grp = w.d.group.layer;
        if (w.name == "v.blk.1.qkv.weight") vis_blk1_grp = w.d.group.layer;
    }
    CHECK_EQ(vis_blk0_grp, 5);
    CHECK_EQ(vis_blk1_grp, 6);
}

/* ==================================================================== GLP control vectors */
namespace {

/* The 4-layer model with a GLP control vector whose alpha is `scales[l]` at layer l (0: not
 * steered), and its decode, 8-row and 40-row prefill and one-token steps, steered or not. `refuse`: an op the
 * fake kernels refuse; `engram`: an Engram block at layer 1; `dspark`: the DSpark drafter declared
 * (declare only, no steps). */
struct CvRun {
    RadBuilder b;
    int rc = RAD_OK;
    std::vector<float> dir, scales;
    RadControlVector cv{};
    std::vector<std::unique_ptr<Kit>> kits;
    std::vector<std::unique_ptr<RadCtx>> steps;
    CvRun(int rank, int world, std::vector<float> sc, bool steer, const char* refuse = nullptr,
          bool engram = false, bool dspark = false)
        : scales(std::move(sc)) {
        Ds41Meta dm(2, false, dspark, 4, engram);
        b.kv_block = 2;
        if (refuse) b.refuse.insert(refuse);
        ds41_encs(b);
        RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        dir.assign(4 * 256, 0.0f);
        cv.dir = dir.data();
        cv.scales = scales.data();
        cv.n_embd = 256;
        cv.n_layers = 4;
        cv.rank = 1;
        if (!scales.empty()) build.cvec = &cv;
        if (dspark) build.max_spec = 3;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return; }
        if (dspark) return;
        kits.push_back(kit(b, { 1, 1 }, {}));
        kits.push_back(kit(b, {}, { 8 }, 0));
        kits.push_back(kit(b, {}, { 40 }, 0));
        kits.push_back(kit(b, { 1 }, {}));
        for (auto& k : kits) k->b.control_vector = steer ? 1 : 0;
        steps = run_passes(b, deepseek41::step, { kits[0].get(), kits[1].get(), kits[2].get(), kits[3].get() },
                           rank, world);
    }
};

}  // namespace

/* GLP's hc_fold_pre_engram site (core/cvec.cpp, read_glp), on one rank and on each of three. A
 * vector that is loaded but not asked for changes no issued op: every step issues the stock
 * program, op for op. A steered step issues one hc_project_mean after each steered layer's post
 * (direction l), one single-stream hc_project on the summed attention output of each layer whose
 * row l + 1 is steered (right behind its all-reduce on three ranks, the fused
 * all-reduce + post given up for it), and a collapse + norm again behind each fold whose fused post
 * collapsed the streams first; nothing else changes, and the step lint finds no new kind of
 * hazard. The last layer steered also redoes the final collapse. Alpha 0 declares no op. With and
 * without an Engram layer (row-sharded and gathered at three ranks), with the step trims on and the
 * three-rank fused all-reduce + post taken where the rows fit it: the defaults, checked here. */
TEST(ds41_glp_vector_folds_after_each_steered_layer_and_projects_the_writer_one_layer_on) {
    CHECK_EQ(deepseek41::step_trims, 7);
    CHECK(deepseek41::ar_pcn3);
    CHECK(deepseek41::engram_split);
    int redo_seen = 0, fin_seen = 0, fused_seen = 0, gath_seen = 0;
    for (bool engram : { false, true })
    for (const std::vector<float>& sc : { std::vector<float>{ 0, 1.5f, 1.5f, 0 },
                                          std::vector<float>{ 0, 1, 1, 1 },
                                          std::vector<float>{ 0, 0, 0, 0 } }) {
        int folds = 0, writers = 0;
        for (int l = 1; l < 4; ++l) folds += sc[(size_t)l] != 0.0f;
        for (int l = 0; l + 1 < 4; ++l) writers += sc[(size_t)l + 1] != 0.0f;
        for (int world : { 1, 3 }) {
            for (int rank = 0; rank < world; ++rank) {
                CvRun stock(rank, world, {}, false, nullptr, engram);
                REQUIRE_EQ(stock.rc, RAD_OK);
                std::set<std::string> stock_lint;
                for (std::string f : lint_step(stock.b, view(stock.steps))) {
                    f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
                    stock_lint.insert(f);
                }
                CvRun off(rank, world, sc, false, nullptr, engram), on(rank, world, sc, true, nullptr, engram);
                REQUIRE_EQ(off.rc, RAD_OK);
                REQUIRE_EQ(on.rc, RAD_OK);
                CHECK(steps_ok(off.steps));
                CHECK(steps_ok(on.steps));
                CHECK_EQ(count_op(on.b, "hc_project_mean"), folds);
                CHECK_EQ(count_op(on.b, "hc_project"), writers);
                if (folds == 0) CHECK_EQ(on.b.ops.size(), stock.b.ops.size());
                const auto& m = *deepseek41::models[rank];
                for (size_t i = 0; i < stock.steps.size(); ++i) {
                    const auto base = issued_ops(stock.b, *stock.steps[i]);
                    fused_seen += count_issued(base, "ar_mhc_post_collapse_rmsnorm") > 0;
                    gath_seen += engram && world == 3 && count_issued(base, "all_gather") > 0;
                    CHECK(issued_ops(off.b, *off.steps[i]) == base);
                    const auto got = issued_ops(on.b, *on.steps[i]);
                    CHECK_EQ(count_issued(got, "hc_project_mean"), folds);
                    CHECK_EQ(count_issued(got, "hc_project"), writers);
                    const bool fused_rows = true;   /* lab kArPcnMaxRows = 96 covers T = 40 */
                    int ar_f = 0, redo = 0;
                    for (int l = 0; l < 4; ++l) {
                        const auto& L = m.layers[(size_t)l];
                        if (sc[(size_t)l] != 0.0f) {
                            const bool fin = l == 3 && m.pcn_fin;
                            fin_seen += fin;
                            redo += fin || (l + 1 < 4 && m.layers[(size_t)l + 1].cv_cn) ||
                                    (l + 1 < 4 && m.zero && fused_rows && m.layers[(size_t)l + 1].ar_pcn_a);
                        }
                        ar_f += fused_rows && L.ar_pcn_f && l + 1 < 4 && sc[(size_t)l + 1] != 0.0f;
                    }
                    /* the writer's layers trade the fused all-reduce + post for the pair */
                    CHECK_EQ(count_issued(got, "ar_mhc_post_collapse_rmsnorm"),
                             count_issued(base, "ar_mhc_post_collapse_rmsnorm") - ar_f);
                    CHECK_EQ(got.size(), base.size() + (size_t)(folds + writers + redo + ar_f));
                    redo_seen += redo;
                    for (size_t k = 0; world == 3 && k < got.size(); ++k)
                        if (got[k] == "hc_project") CHECK(k > 0 && got[k - 1] == "all_reduce");
                }
                std::set<std::string> got_lint;
                for (std::string f : lint_step(on.b, view(on.steps))) {
                    f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
                    got_lint.insert(f);
                }
                CHECK_EQ(new_lint(got_lint, stock_lint), (size_t)0);
            }
        }
    }
    CHECK(redo_seen > 0);   /* the fused posts are declared here, so the redo paths ran */
    CHECK(fused_seen > 0);  /* the three-rank fused all-reduce + post ran */
    CHECK(gath_seen > 0);   /* the row-sharded Engram projection ran */
    CHECK(fin_seen > 0);
}

/* GLP applies a file in full or not at all (GLP.md, reader rule 8). Where either half -- the fold's
 * hc_project_mean or the companion writer's hc_project -- resolves to no kernel, declare refuses
 * the model rather than serve it with one half steered. */
TEST(ds41_glp_vector_is_refused_where_the_fold_or_the_writer_has_no_kernel) {
    for (const char* op : { "hc_project_mean", "hc_project" })
        for (int world : { 1, 3 })
            for (int rank = 0; rank < world; ++rank) {
                CvRun r(rank, world, { 0, 1, 1, 1 }, true, op);
                CHECK(r.rc < 0);
            }
    CvRun ok(0, 1, { 0, 1, 1, 1 }, true);
    CHECK_OK(ok.rc);
}

/* The fold sits in the trunk only, so a GLP vector is not served beside the DSpark drafter: declare
 * refuses the pair on every rank, and the same deployment declares with the drafter and no vector. */
TEST(ds41_glp_vector_is_refused_beside_the_dspark_drafter) {
    for (int world : { 1, 3 })
        for (int rank = 0; rank < world; ++rank) {
            CvRun both(rank, world, { 0, 1, 1, 1 }, true, nullptr, false, true);
            CHECK_EQ(both.rc, RAD_E_UNSUPPORTED);
            CvRun drafter(rank, world, {}, false, nullptr, false, true);
            CHECK_OK(drafter.rc);
            CHECK(deepseek41::models[(size_t)rank]->dsp.on);
        }
}
