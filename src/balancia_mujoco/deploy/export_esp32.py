"""Export trained Stable-Baselines3 PPO policies to standalone C/C++ headers."""

from pathlib import Path

import torch
from stable_baselines3 import PPO


def export_policy_to_c_header(model_path: Path, output_file: Path) -> None:
    """Export an SB3 PPO actor MLP to a pure-C header file for ESP32/Arduino."""
    print(f"Loading model from {model_path} ...")
    model = PPO.load(str(model_path), device="cpu")
    policy = model.policy

    weights = []
    biases = []

    for layer in policy.mlp_extractor.policy_net:
        if isinstance(layer, torch.nn.Linear):
            weights.append(layer.weight.detach().cpu().numpy())
            biases.append(layer.bias.detach().cpu().numpy())

    action_layer = policy.action_net
    weights.append(action_layer.weight.detach().cpu().numpy())
    biases.append(action_layer.bias.detach().cpu().numpy())

    num_layers = len(weights)
    print(f"Extracted {num_layers} policy layers:")
    for i, w in enumerate(weights):
        print(f"  Layer {i}: in_features={w.shape[1]}, out_features={w.shape[0]}")

    in_dim = weights[0].shape[1]
    out_dim = weights[-1].shape[0]
    arch = [w.shape[1] for w in weights]

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write("/*\n")
        f.write(" * Auto-generated neural network policy weights for ESP32 / Arduino\n")
        f.write(f" * Input dimension  : {in_dim}\n")
        f.write(f" * Output dimension : {out_dim}\n")
        f.write(f" * Architecture     : {arch} -> {out_dim}\n")
        f.write(" * Activation       : Tanh (hidden layers), Linear (output)\n")
        f.write(" */\n\n")
        f.write("#ifndef POLICY_NET_H\n")
        f.write("#define POLICY_NET_H\n\n")
        f.write("#include <math.h>\n\n")
        f.write(f"#define NN_INPUT_DIM  {in_dim}\n")
        f.write(f"#define NN_OUTPUT_DIM {out_dim}\n\n")

        for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
            rows, cols = w.shape
            f.write(f"// Layer {i} Weights [{rows}][{cols}]\n")
            f.write(f"static const float W{i}[{rows}][{cols}] = {{\n")
            for r in range(rows):
                row_str = ", ".join(f"{val:.8f}f" for val in w[r])
                f.write(f"    {{ {row_str} }},\n")
            f.write("};\n\n")

            f.write(f"// Layer {i} Biases [{rows}]\n")
            bias_str = ", ".join(f"{val:.8f}f" for val in b)
            f.write(f"static const float B{i}[{rows}] = {{ {bias_str} }};\n\n")

        f.write("/**\n")
        f.write(" * Fast forward inference pass on microcontroller (pure C, zero dependencies).\n")
        f.write(" * @param obs Input observation array [pitch, pitch_rate, forward_vel, lv, rv, target_vel]\n")
        f.write(" * @param action Output action array [u_balance] in [-1.0, 1.0]\n")
        f.write(" */\n")
        f.write("static inline void policy_predict(const float obs[NN_INPUT_DIM], float action[NN_OUTPUT_DIM]) {\n")

        for i in range(num_layers - 1):
            dim = weights[i].shape[0]
            f.write(f"    float h{i}[{dim}];\n")

        f.write("\n")

        for layer_idx in range(num_layers - 1):
            rows, cols = weights[layer_idx].shape
            src_var = "obs" if layer_idx == 0 else f"h{layer_idx - 1}"
            f.write(f"    // Forward Layer {layer_idx}\n")
            f.write(f"    for (int i = 0; i < {rows}; i++) {{\n")
            f.write(f"        float sum = B{layer_idx}[i];\n")
            f.write(f"        for (int j = 0; j < {cols}; j++) {{\n")
            f.write(f"            sum += W{layer_idx}[i][j] * {src_var}[j];\n")
            f.write("        }\n")
            f.write(f"        h{layer_idx}[i] = tanhf(sum);\n")
            f.write("    }\n\n")

        last_idx = num_layers - 1
        last_rows, last_cols = weights[last_idx].shape
        last_src = "obs" if num_layers == 1 else f"h{last_idx - 1}"
        f.write("    // Output Layer -> Action\n")
        f.write(f"    for (int i = 0; i < {last_rows}; i++) {{\n")
        f.write(f"        float sum = B{last_idx}[i];\n")
        f.write(f"        for (int j = 0; j < {last_cols}; j++) {{\n")
        f.write(f"            sum += W{last_idx}[i][j] * {last_src}[j];\n")
        f.write("        }\n")
        f.write("        if (sum > 1.0f) sum = 1.0f;\n")
        f.write("        if (sum < -1.0f) sum = -1.0f;\n")
        f.write("        action[i] = sum;\n")
        f.write("    }\n")
        f.write("}\n\n")
        f.write("#endif // POLICY_NET_H\n")

    print(f"Successfully generated C/C++ header: {output_file}")
