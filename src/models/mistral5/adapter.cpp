// src/models/mistral5/adapter.cpp - Nano's registration: its flags, tokenizer and reply form.
#include "engine.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/program/options.hpp"

namespace basalt::models::mistral5 {
void tekken(const char* text, size_t size, std::vector<size_t>& ends);
namespace {
using namespace model;
class Adapter final : public ModelAdapter {
public:
    const char* arch() const override { return "mistral5"; }
    std::string validate(const GgufFile& m) const override {
        auto* a = m.get("general.architecture");
        auto* v = m.get("tokenizer.ggml.tokens");
        if (!a || a->s != arch() || !v || v->count != V)
            return "invalid Nano metadata";
        return {};
    }
    ModelDesc describe(const GgufFile&) const override { return description(); }
    std::unique_ptr<LoadedModel> make_model() const override { return make_engine(); }
    TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", arch()}; }
    int max_slots() const override { return 8; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    program::GpuModes gpu_modes() const override { return {2, 0, 0, true}; }
    TokenNames token_names() const override { return {{"</s>"}, "[INST]", "[IMG]", "", "", ""}; }
    PreTokenizer pretokenizer() const override { return {"mistral5", tekken, true}; }
    // A call is [TOOL_CALLS]NAME[ARGS]{...}; several follow each other.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }
    program::grammar::ReplyForm reply_form() const override { return {"[THINK]", "[/THINK]", "", "", true}; }
    KvFormats kv_formats() const override { return {{"fp8"}}; }
    bool apply_flag(const FlagRow& row, const FlagValue& value, FlagArgs&, program::CommonOptions&, int&) const override {
        if (row.id != Flag::expert_profile_save)
            return false;
        options().profile_save = value.text;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        core::ModelFile file;
        std::string err;
        const auto* ts = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) ? file.meta().get("tensors") : nullptr;
        const bool drafter = ts && (ts->get("mtp_linear.weight") || ts->get("mtp.eh_proj"));
        if (!o.spec_given)
            o.spec = drafter || o.suffix_draft > 0 ? kWindow : 0;
        if (o.spec > kWindow) {
            log::error("basalt mistral5", "--spec takes at most %d", kWindow);
            return 2;
        }
        if (o.kv.empty())
            o.kv = "fp8";
        return check_kv(kv_formats(), o.kv, "basalt mistral5");
    }
};
} // namespace
std::unique_ptr<model::ModelAdapter> make_adapter() {
    return std::make_unique<Adapter>();
}
} // namespace basalt::models::mistral5
