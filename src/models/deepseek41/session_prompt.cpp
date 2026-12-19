// src/models/deepseek41/session_prompt.cpp - Session prompt prefill: chunks, images, embeddings, the prompt path open and close, and the feature taps.
#include "models/deepseek41/session_internal.hpp"

namespace basalt::models::deepseek41 {

// A long read can allocate lazy library buffers beyond the planner's tensor
// sizes. Request this slack only while lending, not in the decode reserve.
static constexpr uint64_t kPromptLendSlack = 256ull << 20;

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    for (const auto& ops : op_) if (ops) ops->route_prefill(true);
    if (!prefillp::may_resume(r.pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
    sync_rewind(r.pos);
    settle_tier();
    {
        std::string fe;
        if (!flush_features(r.pos, fe)) return {model::Status::Error, fe};
    }
    if (!in_prompt_ || r.pos == 0) {
        forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
        reopen_plan_ = 0;
    }
    in_prompt_ = r.more;
    if (r.n_tokens > 1 && std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt) {
        std::string err;
        const int batched = r.n_tokens;
        // a read closed between chunks for the windows reopens for its remaining tokens, so a short
        // trailing remainder stays on the short-prompt path beside the warm VRAM tier instead of re-lending it
        const int prev_plan = reopen_plan_;
        const int plan_tokens = prefillp::plan_chunk_tokens(reopen_plan_, r.total_tokens, r.n_tokens, r.more);
        reopen_plan_ = 0;
        // a final short tail after a yield boundary runs decode windows on the whole tier
        // instead of reopening a prompt workspace just for a handful of tokens
        const int step_tail = m_.prompt_dims().stq_dq_bytes > 0 ? kStqStepTailTokens : kStepTailTokens;
        if (!prefill_ && !r.more && r.n_tokens < step_tail && std::max(prev_plan, plan_tokens) >= kLendTierTokens) {
            if (!ensure_positions(r.pos + r.n_tokens, err)) return prompt_failed(err);
            if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {model::Status::Error, err};
            }
            return {};
        }
        {
            if (plan_tokens > prefillp::kShortPrompt) release_short_prompt();
            open_prompt_path(plan_tokens);
            if (plan_tokens >= kLendTierTokens && !m_.tiers().keep_main_expert_homes)
                lend_tiers(prefill_lend_bytes(plan_tokens));
            // the caches take their memory before the prompt workspaces do
            if (!ensure_positions(r.pos + r.n_tokens, err)) return positions_failed(err);
            if (!prefill_ && !make_prefill_fit(plan_tokens, err)) {
                // a long context's caches left no room: a short prompt/tail runs decode windows
                // beside the hot VRAM tier without lending it; a longer read borrows the tier's memory
                if (r.n_tokens < kStepFallbackTokens) {
                    if (short_prompt_) {
                        short_prompt_ = false;
                        if (!r.more) in_prompt_ = false;
                    } else {
                        close_prompt_path(/*reset_prompt=*/!r.more);
                    }
                    if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                        in_prompt_ = false;
                        return {model::Status::Error, err};
                    }
                    return {};
                }
                err.clear();
                short_prompt_ = false;
                lend_tiers(prefill_lend_bytes(plan_tokens));
                if (!make_prefill_fit(plan_tokens, err)) {
                    err.clear();
                    lend_tiers();
                    if (!make_prefill_fit(plan_tokens, err)) return prompt_no_room(err);
                }
            }
            if (split_) prefill_->open_split_shares(plan_tokens);
            prefill_->progress = r.progress;
            prefill_->live = r.live;
            prefill_->stop = r.stop;
            tap_features();
            if (!prefill_->run(r.tokens, batched, r.pos, r.rows_after, hist_, err, r.next_tokens, r.next_n))
                return prompt_failed(err);
            kv_valid_ = (int64_t) hist_.size();
            if (prefill_->left_rows()) whole_from_ = prefillp::whole_from(r.pos + r.n_tokens + r.rows_after, kWindow);
            if (!r.more) {
                close_prompt_path();
            } else if (r.between) {   // the windows run on the whole tier between the chunks
                reopen_plan_ = plan_tokens;
                close_prompt_path(/*reset_prompt=*/false);
            }
        }
        return {};
    }
    // a short tail of a read in chunks takes the decode path on the whole tier, as after a read that closed for the windows
    if (prefill_ && !short_prompt_) close_prompt_path(/*reset_prompt=*/false);
    {
        std::string err;
        if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
            in_prompt_ = false;
            return {model::Status::Error, err};
        }
    }
    if (r.progress) r.progress(r.n_tokens);
    return {};
}

model::Result Session::prepare() {
    std::string e;
    // Allocate small pinned staging (CardScratch, h_x, h_rows) for every card before any card's ExpertTier pins host RAM.
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->ensure_staging(e)) return {model::Status::Error, e};
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c] && !op_[(size_t) c]->expert_tier(e) && !e.empty()) return {model::Status::Error, e};
    return {};
}

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) n += op_[(size_t) c]->turn_bytes();
    return n;
}

void Session::end_prompt() {
    in_prompt_ = false;
    reopen_plan_ = 0;
    last_drawn_.drawn = false;
    has_sampling_ = false;
    if (prefill_) {
        prefill_->cancel_ahead();
        close_prompt_path();
    }
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (bias == nullptr) {   // no bias to upload, so no card to reach
        draws_.set_bias(nullptr, nullptr, e);
        return {};
    }
    ToCard hc(*this, head_);   // the bias rides the head card's stream into its draw
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, e};
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid&) {
    std::string err;
    const int device = m_.vision_device();
    const int owner = split_ && device == m_.card_device(1) ? 1 : 0;
    const bool on_main = device == m_.card_device(owner);
    core::ExpertTier* t = nullptr;
    {
        core::OnDevice on(m_.card_device(owner));
        if (op_[(size_t) owner]) t = op_[(size_t) owner]->expert_tier(err);
    }
    core::OnDevice here(device);
    if (!image_) {   // this slot's image buffers, filled per request
        image_ = t ? m_.prompt_host().take_image() : nullptr;
        if (!image_) return {model::Status::Error, err.empty() ? "deepseek41: no image buffers for this slot" : err};
    }
    vision::Image& img = image_->picture;
    if (!vision::decode_image(data, bytes, img, err)) { images_done(); return {model::Status::Error, err}; }
    // The encoder's weights and this picture's work buffers go above the VRAM reserve: in what the tier's extra copies
    // leave, else in the room of all its copies; images_done gives it back. The room is read on the encoder's card.
    const auto above_floor = [&] {
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
        return !on_main || !t || free_b >= t->free_floor();
    };
    const auto lend_main = [&] {
        if (!on_main || !t) return false;
        cudaStreamSynchronize(stream_on(owner));
        t->lend_all();
        return true;
    };
    if (vis_ && !vis_->fits(plan_image(img.w, img.h, vis_merge_, vis_min_pixels_))) release_vision();
    if (!vis_) {
        release_short_prompt();
        cudaStreamSynchronize(stream_on(owner));
        vis_borrowed_ = true;
        if (on_main && t) t->shrink();
        vision::Mmproj mp;
        if (!m_.open_mmproj(mp, err)) { images_done(); return {model::Status::Error, err}; }
        vis_merge_ = mp.hp().merge;
        vis_min_pixels_ = mp.hp().min_pixels;
        vis_ = std::make_unique<VisionEncoder>();
        bool loaded = false;
        if (!on_main && t && t->peer() && t->peer()->device() == device) {
            const VisionPlan pl = plan_image(img.w, img.h, vis_merge_, vis_min_pixels_);
            void* storage = nullptr;
            uint64_t capacity = 0;
            if (!t->borrow_peer_workspace(VisionEncoder::required_bytes(mp, pl), storage, capacity, err)) {
                images_done();
                return {model::Status::Error, err};
            }
            vis_peer_borrowed_ = true;
            const core::OnDevice on(device);
            loaded = vis_->init_borrowed(mp, m_.vision_blas(), storage, capacity, err);
        } else {
            const core::OnDevice on(device);
            loaded = vis_->init(mp, m_.vision_blas(), err);
        }
        if (!loaded && lend_main()) {
            vis_ = std::make_unique<VisionEncoder>();
            err.clear();
            loaded = vis_->init(mp, m_.vision_blas(), err);
        }
        if (!loaded) { images_done(); return {model::Status::Error, err}; }
    }
    const VisionPlan pl = plan_image(img.w, img.h, vis_merge_, vis_min_pixels_);
    bool room = vis_->reserve(pl, err) && above_floor();
    if (!room && lend_main()) {
        err.clear();
        room = vis_->reserve(pl, err) && above_floor();
    }
    if (!room) {
        if (err.empty()) err = "not enough free device memory for the image encoder above the VRAM reserve";
        images_done();
        return {model::Status::Error, err};
    }
    std::vector<float>& patches = image_->patches;
    image_patches(img, pl, patches);
    if (!vis_->encode(patches, pl, rows, err)) { images_done(); return {model::Status::Error, err}; }
    n_rows = pl.n_tokens();
    return {};
}

void Session::images_done() {
    release_vision();
    if (image_) image_->release();
}

void Session::release_vision() {
    if (!vis_borrowed_) return;
    vis_borrowed_ = false;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    vis_.reset();
    std::string e;
    const int device = m_.vision_device();
    const int owner = split_ && device == m_.card_device(1) ? 1 : 0;
    if (device != m_.device() && !m_.vision_blas().close(e))
        basalt::log::warn("basalt deepseek41", "image product handle stays allocated: %s", e.c_str());
    core::OnDevice here(m_.card_device(owner));
    if (core::ExpertTier* t = op_[(size_t) owner] ? op_[(size_t) owner]->expert_tier(e) : nullptr) {
        if (vis_peer_borrowed_) {
            if (!t->return_peer_workspace(e))
                basalt::log::warn("basalt deepseek41", "helper image workspace stays borrowed: %s", e.c_str());
        } else if (device == m_.card_device(owner)) {
            if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow_start();
        }
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->grow_finish();
    }
    vis_peer_borrowed_ = false;
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
    sync_rewind(pos);
    settle_tier();
    std::string err;
    if (n_rows > prefillp::kShortPrompt) release_short_prompt();
    if (!in_prompt_ || pos == 0) forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
    reopen_plan_ = 0;
    in_prompt_ = true;   // keep prompt state across text -> image -> text so trailing text chunks do not forget mid-prompt
    open_prompt_path(n_rows);
    if (!ensure_positions(pos + n_rows, err)) return positions_failed(err);
    if (!prefill_ && !make_prefill_fit(n_rows, err)) {
        err.clear();
        short_prompt_ = false;
        lend_tiers(prefill_lend_bytes(n_rows));
        if (!make_prefill_fit(n_rows, err)) {
            err.clear();
            lend_tiers();
            if (!make_prefill_fit(n_rows, err)) return prompt_no_room(err);
        }
    }
    if (split_) prefill_->open_split_shares(n_rows);
    tap_features();
    if (!prefill_->run_embeddings(rows, n_rows, pos, hist_, err)) return prompt_failed(err);
    kv_valid_ = (int64_t) hist_.size();
    close_prompt_path(/*reset_prompt=*/false);
    return {};
}

// ---- the KV pool (model/adapter.hpp): each card's compressed caches back from that card's pool (DsModel::kv_pool)
model::Result Session::kv_back(int64_t positions) {
    if (positions > m_.context()) return {model::Status::Refused, "deepseek41: positions past the context"};
    std::string e;
    if (ensure_positions(positions, e)) return {};
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]->kv_pool_short()) return {model::Status::Refused, e};
    return {model::Status::Error, e};
}

// The prompt path's workspaces and the expert tier share the card. The tier opens first; the workspaces size to
// the free memory beside it. Once a prompt has run they are released and the tier takes the memory as extra slots,
// which it gives back before the next prompt allocates them again.
// The prompt workspaces for the largest chunk the free memory carries (a long context's caches have taken part of
// the card). The estimate picks the first size to try, and the free memory left after the allocation confirms it.
bool Session::make_prefill_fit(int tokens, std::string& err) {
    // one session at a time keeps a short read's workspaces (the tier plans for one set): the holder's go first
    void*& holder = m_.short_prompt_holder();
    if (holder && holder != this) static_cast<Session*>(holder)->release_short_prompt();
    const prefillp::Dims d = m_.prompt_dims();
    // what every card holds is what the chunk gets: a split sizes to the tighter card
    uint64_t free_b = ~0ull, total_b = 0;
    std::string why;
    for (int c = 0; c < nc_; ++c) {
        uint64_t f = 0;
        if (!core::device_memory(m_.card_device(c), f, total_b, why)) {
            err = "deepseek41: cannot read the free device memory: " + why;
            return false;
        }
        free_b = std::min(free_b, f);
    }
    // the reserve stays free through the read: the chunk halves to fit above it
    std::string te;
    uint64_t floor_b = 0, loanable = UINT64_MAX;
    core::ExpertTier* tiers[2] = {};
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice on(m_.card_device(c));
        tiers[c] = op_[(size_t) c]->expert_tier(te);
        if (const auto* tier = tiers[c]) floor_b = std::max(floor_b, tier->free_floor());
        loanable = std::min(loanable, tiers[c] ? tiers[c]->loanable_bytes() : 0);
    }
    const bool slabs = tiers[0] && tiers[0]->malloc_slab_backed();
    const bool compact = nc_ == 1 && tiers[0] && tiers[0]->segmented_homes();
    const bool copies = nc_ == 1 && tiers[0] && tiers[0]->segmented_copies();
    const bool on_demand = slabs || compact || copies;
    const bool beside = short_prompt_;
    // No standing short-prompt workspace in the compact arena. Close it and
    // restore borrowed experts on all exits, including a fallback to decode.
    if (compact || copies) short_prompt_ = false;
    const uint64_t margin = std::max(beside ? prefillp::kShortMargin : prefillp::kMargin, floor_b);
    // a short read keeps its reusable 1024-token workspace when the tiers leave room for it; when they do not,
    // plan for its own size: the chunk this prompt needs may be smaller and still fit beside them, so the run
    // reads it without lending the VRAM expert tier
    int plan_t = beside && !on_demand ? prefillp::kShortChunk : tokens;
    prefillp::Fit fit = prefillp::plan_chunk(d, on_demand ? free_b + loanable : free_b, margin, plan_t,
                                           m_.tiers().prefill_chunk, prefillp::kMinChunk, slabs);
    if (beside && !fit.chunk && tokens < plan_t) {
        plan_t = tokens;
        fit = prefillp::plan_chunk(d, free_b, margin, plan_t, m_.tiers().prefill_chunk);
    }
    if (!fit.chunk) {
        err = "deepseek41: " + fit.error;
        return false;
    }
    for (int cap = fit.chunk; cap >= prefillp::kMinChunk; cap = prefillp::next_chunk(cap, slabs)) {
        std::string e;
        if (on_demand) {
            const uint64_t need = prefillp::chunk_bytes(d, cap, plan_t) + margin;
            bool fits = true;
            for (int c = 0; c < nc_; ++c) {
                core::OnDevice on(m_.card_device(c));
                uint64_t free = 0;
                if (core::device_memory(m_.card_device(c), free, total_b, e) && free >= need) continue;
                auto* tier = tiers[c];
                if (!tier) { fits = false; continue; }
                // A segmented loan can be made only once before grow(). Keep the same
                // allowance as prefill_lend_bytes for large chunks, but let a smaller
                // loan through if RAM is tight and the actual buffers can still fit.
                const uint64_t target = (compact || copies) && !beside
                    ? std::min(need + kPromptLendSlack, free + tier->loanable_bytes()) : need;
                if (!tier->lend(target > tier->free_floor() ? target - tier->free_floor() : 0) &&
                    !(target > need && core::device_memory(m_.card_device(c), free, total_b, e) && free >= need))
                    fits = false;
            }
            if (!fits) continue;
        }
        LayerOps* ops_a[2] = {op_[0].get(), op_[1].get()};
        void* sts[2] = {stream_on(0), stream_on(head_)};
        const bool ahead = prefillp::use_ahead(d, cap, plan_t);
        prefill_ = split_ ? make_prefill(m_, ops_a, sts, cap, ahead, e) : make_prefill(m_, *op_[0], stream_on(0), cap, ahead, e);
        const uint64_t after = margin + (d.reuse_stage ? 0 :
            prefillp::chunk_bytes(d, cap, plan_t) - prefillp::workspace_bytes(d, cap));
        bool fits = prefill_ != nullptr;
        for (int c = 0; fits && c < nc_; ++c) {
            uint64_t f = 0;
            std::string w;
            fits = core::device_memory(m_.card_device(c), f, total_b, w) && f >= after;
        }
        if (fits) {
            cudaGetLastError();   // a larger size that did not fit left its error behind
            if (short_prompt_) holder = this;
            return true;
        }
        prefill_.reset();
        if (!e.empty()) err = e;
        if (on_demand && cap > prefillp::kMinChunk && !err.empty())
            basalt::log::info("basalt deepseek41", "prompt workspace: trying a smaller chunk after %d tokens did not fit (%s)",
                              cap, err.c_str());
    }
    if (err.empty()) err = "deepseek41: not enough free device memory for the prompt workspaces";
    return false;
}

uint64_t Session::prefill_lend_bytes(int tokens) const {
    const prefillp::Dims d = m_.prompt_dims();
    int c = m_.tiers().prefill_chunk;
    while (c / 2 >= tokens && c / 2 >= prefillp::kMinChunk) c /= 2;
    return prefillp::chunk_bytes(d, c, tokens) + prefillp::kMargin + kPromptLendSlack;
}

// Both cards' tiers, and both cards' caches: a split run asks each card for its own layers.
// When need_bytes > 0 and segmented VMM lending is active, unmap only enough tail segments for the prompt
// workspaces so the remaining hottest experts stay resident in VRAM; fall back to lend_all() otherwise.
void Session::lend_tiers(uint64_t need_bytes) {
    std::string te;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(te)) {
            if (need_bytes > 0 && (t->partial_lend() || t->segmented_homes() || t->segmented_copies()) &&
                t->lend(need_bytes)) continue;
            t->lend_all();
        }
    }
}

bool Session::ensure_positions(int64_t positions, std::string& err) {
    for (int c = 0; c < nc_; ++c)
        if (!op_[(size_t) c]->ensure_positions(positions, err)) return false;
    return true;
}

// A prompt that cannot run gives its workspaces back and lets the tier take the memory again, so the engine holds
// nothing for it; the request fails with `err` and the next one starts clean. `status` Refused: there was no room
// for it now (the workspaces or the KV pool), and the engine serves on (a batch admission waits for a slot to end).
model::Result Session::prompt_failed(const std::string& err, model::Status status) {
    in_prompt_ = false;
    reopen_plan_ = 0;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    prefill_.reset();
    short_prompt_ = false;
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t) continue;
        if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        t->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->grow_finish();
    }
    return {status, err};
}

model::Result Session::positions_failed(const std::string& err) {
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]->kv_pool_short()) return prompt_no_room(err);
    return prompt_failed(err);
}

void Session::open_prompt_path(int n_tokens) {
    std::string e;
    // the tiers open at their normal size before anything else takes the cards; the workspaces size to what is left
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t || prefill_) return;
    short_prompt_ = n_tokens <= prefillp::kShortPrompt;
    // For a segmented compact tier, make_prefill_fit lends only the deficit
    // of the chosen chunk, after the KV pool has grown.
    if (short_prompt_ || (nc_ == 1 && (t->segmented_homes() || t->segmented_copies()))) return;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) {
            if (tc->segmented_homes()) tc->lend(prefill_lend_bytes(n_tokens));
            else tc->shrink();
        }
    }
}

void Session::settle_tier() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->settle();
    }
}

// A prompt starts, which may change the topic: the lookup counts that pick each card's main card victims start
// again (core::ExpertTier::forget_use; the slots keep their experts).
void Session::forget_tier_use() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->forget_use();
    }
}

void Session::release_short_prompt() {
    if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
    if (!short_prompt_) return;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    prefill_.reset();
    short_prompt_ = false;
}

// A short read's workspaces stay for the next one: the tier planned for them.
void Session::close_prompt_path(bool reset_prompt) {
    if (reset_prompt) in_prompt_ = false;
    std::string e;
    core::ExpertTier* t = ops_->expert_tier(e);
    if (!t) return;
    if (short_prompt_ && !t->malloc_slab_backed()) {
        if (prefill_) prefill_->close_split_shares();
        for (int c = 0; c < nc_; ++c) {
            if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->release_peer_reduce();
        }
        return;
    }
    short_prompt_ = false;
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    prefill_.reset();
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
        if (!tc) continue;
        tc->release_peer_reduce();
        if (!tc->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        tc->grow_start();
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->grow_finish();
    }
}

// A chunk hands the drafter the target features of its last rows: the window a draft after it attends. Each card
// taps into its own feature rows; the flush assembles the slots across cards (with a split the callback runs on
// the card whose layer tapped, where the resolver stands for that card's rows).
void Session::tap_features() {
    if (!drafter_) return;
    prefill_->layer_tap = [this](int il, const float* x, int T, void* st) {
        const int card = m_.card_of(il);
        if (il == feat_first_on_[(size_t) card] && card == drafter_card_) drafter_->after_staging(st);
        const int slot = drafter_->feature_slot(il);
        if (slot < 0) return;
        tap_rows_ = std::min(T, kDsparkWindow);
        const size_t n = (size_t) g_.n_embd;
        dspark_hc_mean(x + (size_t) (T - tap_rows_) * kHcMult * n, tap_rows_, (int) n,
                       dfeat_on(card) + (size_t) slot * n, drafter_->feature_floats(), st);
    };
    prefill_->chunk_done = [this](int T, int64_t pos0, std::string& err) {
        staged_ = false;
        feat_pos0_ = pos0 + T - tap_rows_;
        feat_n_ = tap_rows_;
        tap_rows_ = 0;
        return flush_features(pos0 + T, err);
    };
}

// The features of the last rows before `upto` (the accepted ones) go to the drafter: on a single card holding the
// drafter, project directly from device memory without a host roundtrip; otherwise read each card's slots to host.
bool Session::flush_features(int64_t upto, std::string& err) {
    if (!drafter_ || !feat_n_) return true;
    const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
    feat_n_ = 0;
    if (staged_) {   // the window's rows were made beside it: the accepted ones move into the rings
        staged_ = false;
        if (drafter_->commit(dwin_, feat_pos0_, q, err)) return true;
        if (!err.empty()) return false;
    }
    if (!q) return true;
    if (!split_ && drafter_->device() == cs_[0].dev) {
        return drafter_->inject_device(dwin_, feat_pos0_, q, dfeat_, stream_, err);
    }
    const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
    if (!split_) {
        if (cudaMemcpyAsync(h_dfeat_, dfeat_, (size_t) q * ff * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
                cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
        return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
    }
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        const float* src = dfeat_on(c);
        const cudaStream_t st = stream_on(c);
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
            if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != c) continue;
            for (int r = 0; r < q; ++r)
                if (cudaMemcpyAsync(h_dfeat_ + (size_t) r * ff + sl * n, src + (size_t) r * ff + sl * n,
                                    n * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    err = "deepseek41: cannot read the drafter's features";
                    return false;
                }
        }
        if (core::window_sync::host_sync(st) != cudaSuccess) {
            err = "deepseek41: cannot read the drafter's features";
            return false;
        }
    }
    return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
}

}  // namespace basalt::models::deepseek41
