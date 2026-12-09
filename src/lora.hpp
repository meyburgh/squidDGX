#pragma once

// PEFT LoRA adapter reader for Inkling-2-Mini (adapter_config.json + adapter_model.safetensors).

#include <cstdint>
#include <string>
#include <vector>

namespace squid {

// Where a PEFT module's delta lands in the engine (see LoraLayerModules in engine.hpp).
enum class LoraTarget : uint8_t {
    Qrgs = 0,     // segments: 0 q_proj.linear, 1 relative_position_bias.linear, 2 o_proj.gate_proj, 3 sink_proj
    K = 1,        // k_proj.linear
    V = 2,        // v_proj.linear
    KTaps = 3,    // k_proj.sconv.weight_proj (global layers)
    VTaps = 4,    // v_proj.sconv.weight_proj (global layers)
    O = 5,        // o_proj.linear
    CtrlDown = 6, // {q,k,v,mlp}_message_gate.down_proj (loop layers)
    CtrlForget = 7,
    CtrlGain = 8,
};

struct LoraTensorPair {
    int layer = -1;
    LoraTarget target = LoraTarget::Qrgs;
    int seg = 0;      // segment within the target (Qrgs) or controller stream (0 q, 1 k, 2 v, 3 mlp)
    int rank = 0;
    int in_dim = 0;   // A: [rank, in_dim]
    int out_dim = 0;  // B: [out_dim, rank]
    const uint16_t* a = nullptr; // BF16 bits
    const uint16_t* b = nullptr;
};

struct LoraAdapterData {
    int rank = 0;
    float alpha = 0.0f;
    float scale = 0.0f;
    std::vector<uint8_t> file;            // adapter_model.safetensors bytes (tensor data points here)
    std::vector<std::vector<uint16_t>> converted; // BF16 copies of F32 tensors
    std::vector<LoraTensorPair> pairs;
};

// Reads and validates an adapter directory. On failure returns false and sets *err.
bool lora_read_adapter(const std::string& dir, LoraAdapterData* out, std::string* err);

} // namespace squid
