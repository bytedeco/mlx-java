import org.bytedeco.javacpp.Loader;
import org.bytedeco.mlx.MLX;
import org.bytedeco.mlx.mlx_array;
import org.bytedeco.mlx.MlxArray;
import org.bytedeco.mlx.MlxHandle;
import static org.bytedeco.mlx.global.mlx.*;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * GPU stress for the generated MLX JavaCPP bindings against the local
 * Qwen3.5-0.8B model (safetensors + tokenizer.json).
 *
 * Usage:
 *   java --enable-native-access=ALL-UNNAMED -Xmx4g \
 *     -cp mlx-1.5.14.jar:mlx-native-1.5.14-linux-x86_64.jar:javacpp-1.5.14.jar:. \
 *     MlxQwen35GpuStress <modelDir> [prompts] [tokensPerPrompt]
 */
public class MlxQwen35GpuStress {
    static { Loader.load(org.bytedeco.mlx.presets.mlx.class); }

    private static final Pattern CHUNK_PATTERN = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");
    private static final String[] BYTE_CHARS = buildByteChars();
    private static final int[] GPT2_BYTE_DECODER = buildByteDecoder();

    private final int device = MLX.DEVICE_GPU;
    private final Config config;
    private final BpeTokenizer tokenizer;
    private final MlxHandle bundle;
    private final Map<String, MlxArray> tensors = new HashMap<>();
    private final String prefix;

    public MlxQwen35GpuStress(Path modelDir) throws Exception {
        Path configPath = resolve(modelDir, "config.json");
        Path tokenizerPath = resolve(modelDir, "tokenizer.json");
        Path weightsPath = resolve(modelDir, "model.safetensors", "model.safetensors-00001-of-00001.safetensors");
        this.config = Config.load(configPath);
        this.tokenizer = new BpeTokenizer(tokenizerPath);
        this.bundle = MLX.loadSafetensorsBundle(weightsPath.toString(), device, 0);
        this.prefix = bundle.has("model.language_model.embed_tokens.weight")
                ? "model.language_model." : "model.";
        System.out.println("bundle tensors=" + bundle.size() + " prefix=" + prefix
                + " layers=" + config.numLayers + " fullAttnInterval=" + config.fullAttentionInterval);
        warmupWeights();
    }

    private static Path resolve(Path dir, String... names) throws Exception {
        for (String name : names) {
            Path p = dir.resolve(name);
            if (Files.exists(p)) return p;
        }
        throw new IllegalArgumentException("missing file in " + dir + ": " + Arrays.toString(names));
    }

    private void warmupWeights() {
        get(prefix + "embed_tokens.weight");
        get(prefix + "norm.weight");
        if (!bundle.has("lm_head.weight")) get(prefix + "embed_tokens.weight");
        for (int layer = 0; layer < config.numLayers; layer++) {
            String p = prefix + "layers." + layer + ".";
            get(p + "input_layernorm.weight");
            get(p + "post_attention_layernorm.weight");
            get(p + "mlp.gate_proj.weight");
            get(p + "mlp.up_proj.weight");
            get(p + "mlp.down_proj.weight");
            if (layer % config.fullAttentionInterval == config.fullAttentionInterval - 1) {
                String a = p + "self_attn.";
                get(a + "q_proj.weight");
                get(a + "k_proj.weight");
                get(a + "v_proj.weight");
                get(a + "o_proj.weight");
                get(a + "q_norm.weight");
                get(a + "k_norm.weight");
            } else {
                String a = p + "linear_attn.";
                get(a + "in_proj_qkv.weight");
                get(a + "in_proj_z.weight");
                get(a + "in_proj_a.weight");
                get(a + "in_proj_b.weight");
                get(a + "conv1d.weight");
                get(a + "A_log");
                get(a + "dt_bias");
                get(a + "norm.weight");
                get(a + "out_proj.weight");
            }
        }
        System.out.println("cached GPU weight tensors=" + tensors.size()
                + " active=" + MLX.activeMemory() + " cache=" + MLX.cacheMemory());
    }

    private MlxArray get(String name) {
        return tensors.computeIfAbsent(name, n -> {
            if (!bundle.has(n)) throw new IllegalArgumentException("missing tensor: " + n);
            return bundle.get(n, device, 0);
        });
    }

    public String generate(String prompt, int maxNewTokens) {
        int[] promptTokens = tokenizer.encode(prompt);
        System.out.println("prompt tokens=" + promptTokens.length);
        int[] generated = new int[Math.max(1, maxNewTokens)];
        int count = 0;
        MlxArray[] convState = new MlxArray[config.numLayers];
        MlxArray[] ssmState = new MlxArray[config.numLayers];
        MlxArray[] keys = new MlxArray[config.numLayers];
        MlxArray[] values = new MlxArray[config.numLayers];
        MlxArray hidden = null;
        try {
            for (int pos = 0; pos < promptTokens.length; pos++) {
                hidden = embedding(promptTokens[pos]);
                hidden = forwardLayers(hidden, pos, convState, ssmState, keys, values);
            }
            for (int step = 0; step < maxNewTokens && hidden != null; step++) {
                int pos = promptTokens.length - 1 + step;
                int next = greedy(hidden);
                generated[count++] = next;
                if (next == config.eosTokenId || next == config.imEndTokenId) break;
                if (step + 1 >= maxNewTokens) break;
                hidden = embedding(next);
                hidden = forwardLayers(hidden, pos + 1, convState, ssmState, keys, values);
            }
            String text = tokenizer.decode(Arrays.copyOf(generated, count));

            int thinkEnd = text.indexOf("</think>");
            return thinkEnd >= 0 ? text.substring(thinkEnd + "</think>".length()).trim() : text.trim();
        } finally {
            closeAll(convState);
            closeAll(ssmState);
            closeAll(keys);
            closeAll(values);
            MLX.clearCache();
        }
    }

    private MlxArray forwardLayers(MlxArray hidden, int pos,
                                   MlxArray[] convState, MlxArray[] ssmState,
                                   MlxArray[] keys, MlxArray[] values) {
        for (int layer = 0; layer < config.numLayers; layer++) {
            String p = prefix + "layers." + layer + ".";
            MlxArray normed = MLX.rmsNorm(hidden, get(p + "input_layernorm.weight"), config.rmsNormEps, device, 0);
            MlxArray attn;
            if (layer % config.fullAttentionInterval == config.fullAttentionInterval - 1) {
                attn = fullAttention(normed, p + "self_attn.", pos, layer, keys, values);
            } else {
                attn = linearAttention(normed, p + "linear_attn.", layer, convState, ssmState);
            }
            String outProj = (layer % config.fullAttentionInterval == config.fullAttentionInterval - 1)
                    ? p + "self_attn.o_proj.weight" : p + "linear_attn.out_proj.weight";
            MlxArray proj = linear(attn, get(outProj));
            MlxArray residual = MLX.add(hidden, proj, device, 0);
            close(normed, attn, proj, hidden);
            MlxArray normed2 = MLX.rmsNorm(residual, get(p + "post_attention_layernorm.weight"),
                    config.rmsNormEps, device, 0);
            MlxArray gate = linear(normed2, get(p + "mlp.gate_proj.weight"));
            MlxArray up = linear(normed2, get(p + "mlp.up_proj.weight"));
            MlxArray sig = MLX.sigmoid(gate, device, 0);
            MlxArray gated = MLX.multiply(gate, sig, device, 0);
            MlxArray act = MLX.multiply(gated, up, device, 0);
            MlxArray down = linear(act, get(p + "mlp.down_proj.weight"));
            MlxArray out = MLX.add(residual, down, device, 0);
            close(normed2, gate, up, sig, gated, act, down, residual);
            hidden = out;
        }
        return hidden;
    }

    private MlxArray linearAttention(MlxArray x, String p, int layer,
                                     MlxArray[] convState, MlxArray[] ssmState) {
        int seq = x.shape()[0];
        int nk = config.linearNumKeyHeads;
        int nv = config.linearNumValueHeads;
        int dk = config.linearKeyHeadDim;
        int dv = config.linearValueHeadDim;
        int kw = config.linearConvKernelDim;
        int keyDim = nk * dk;
        int valueDim = nv * dv;
        int convDim = 2 * keyDim + valueDim;

        MlxArray qkv = linear(x, get(p + "in_proj_qkv.weight"));
        MlxArray zProj = linear(x, get(p + "in_proj_z.weight"));
        MlxArray bProj = linear(x, get(p + "in_proj_b.weight"));
        MlxArray aProj = linear(x, get(p + "in_proj_a.weight"));

        MlxArray qIn = MLX.reshape(MLX.slice(qkv, new int[]{0, 0},
                new int[]{seq, keyDim}, null, device, 0), new int[]{seq, nk, dk}, device, 0);
        MlxArray kIn = MLX.reshape(MLX.slice(qkv, new int[]{0, keyDim},
                new int[]{seq, 2 * keyDim}, null, device, 0), new int[]{seq, nk, dk}, device, 0);
        MlxArray vIn = MLX.reshape(MLX.slice(qkv, new int[]{0, 2 * keyDim},
                new int[]{seq, convDim}, null, device, 0), new int[]{seq, nv, dv}, device, 0);
        MlxArray z = MLX.reshape(zProj, new int[]{seq, nv, dv}, device, 0);
        MlxArray bIn = MLX.reshape(bProj, new int[]{seq, nv}, device, 0);
        MlxArray aIn = MLX.reshape(aProj, new int[]{seq, nv}, device, 0);
        close(qkv, zProj, bProj, aProj);

        MlxArray mixedQkv = MLX.concatenate3(
                MLX.reshape(qIn, new int[]{seq, keyDim}, device, 0),
                MLX.reshape(kIn, new int[]{seq, keyDim}, device, 0),
                MLX.reshape(vIn, new int[]{seq, valueDim}, device, 0), 1, device, 0);
        close(qIn, kIn, vIn);
        MlxArray xConv = MLX.transpose(mixedQkv, device, 0);

        MlxArray w = MLX.astype(get(p + "conv1d.weight"), MLX.DTYPE_FLOAT32, device, 0);
        MlxArray w2d = MLX.reshape(w, new int[]{convDim, kw}, device, 0);
        close(w);
        if (convState[layer] == null) {
            convState[layer] = MLX.zeros(new int[]{convDim, kw - 1},
                    MLX.DTYPE_FLOAT32, device, 0);
        }
        MlxArray stacked = MLX.concatenate3(convState[layer], xConv, null, 1, device, 0);
        convState[layer] = MLX.slice(stacked, new int[]{0, seq},
                new int[]{convDim, seq + kw - 1}, null, device, 0);
        close(xConv);

        MlxArray[] convTerms = new MlxArray[kw];
        for (int t = 0; t < kw; t++) {
            MlxArray windowT = MLX.slice(stacked, new int[]{0, t},
                    new int[]{convDim, t + seq}, null, device, 0);
            MlxArray weightT = MLX.reshape(MLX.slice(w2d, new int[]{0, kw - 1 - t},
                    new int[]{convDim, kw - t}, null, device, 0), new int[]{convDim, 1}, device, 0);
            convTerms[t] = MLX.multiply(windowT, weightT, device, 0);
            close(windowT, weightT);
        }
        close(stacked, w2d);
        MlxArray convSum = convTerms[0];
        for (int t = 1; t < kw; t++) {
            MlxArray next = MLX.add(convSum, convTerms[t], device, 0);
            close(convSum, convTerms[t]);
            convSum = next;
        }
        MlxArray convSilu = MLX.multiply(convSum, MLX.sigmoid(convSum, device, 0), device, 0);
        close(convSum);
        MlxArray convOut = MLX.transpose(convSilu, device, 0);
        close(convSilu);
        close(convSum);

        MlxArray q = MLX.reshape(MLX.slice(convOut, new int[]{0, 0},
                new int[]{seq, keyDim}, null, device, 0), new int[]{seq, nk, dk}, device, 0);
        MlxArray k = MLX.reshape(MLX.slice(convOut, new int[]{0, keyDim},
                new int[]{seq, 2 * keyDim}, null, device, 0), new int[]{seq, nk, dk}, device, 0);
        MlxArray v = MLX.reshape(MLX.slice(convOut, new int[]{0, 2 * keyDim},
                new int[]{seq, convDim}, null, device, 0), new int[]{seq, nv, dv}, device, 0);
        close(convOut);

        MlxArray qNorm = l2norm(q, config.rmsNormEps);
        MlxArray kNorm = l2norm(k, config.rmsNormEps);
        MlxArray qScaled = qNorm;
        close(q, k);

        MlxArray dtBias = MLX.astype(get(p + "dt_bias"), MLX.DTYPE_FLOAT32, device, 0);
        MlxArray aLog = MLX.astype(get(p + "A_log"), MLX.DTYPE_FLOAT32, device, 0);
        MlxArray gDecay = wrap(mlx_op_exp(MLX.multiply(aLog,
                MLX.scalar(-1.0, MLX.DTYPE_FLOAT32), device, 0), device, 0, MLX.error()));
        MlxArray aPlusBias = MLX.add(aIn, dtBias, device, 0);
        MlxArray beta = MLX.sigmoid(bIn, device, 0);
        MlxArray g = MLX.multiply(gDecay, softplus(aPlusBias), device, 0);
        close(aLog, gDecay, aPlusBias);

        MlxArray state = ssmState[layer] == null
                ? MLX.zeros(new int[]{nv, dk, dv}, MLX.DTYPE_FLOAT32, device, 0)
                : ssmState[layer];
        MlxArray[] outputs = new MlxArray[seq];
        for (int i = 0; i < seq; i++) {
            try {
            MlxArray qt = MLX.astype(MLX.reshape(MLX.slice(qScaled, new int[]{i, 0, 0},
                    new int[]{i + 1, nk, dk}, null, device, 0), new int[]{nk, dk}, device, 0),
                    MLX.DTYPE_FLOAT32, device, 0);
            MlxArray kt = MLX.astype(MLX.reshape(MLX.slice(kNorm, new int[]{i, 0, 0},
                    new int[]{i + 1, nk, dk}, null, device, 0), new int[]{nk, dk}, device, 0),
                    MLX.DTYPE_FLOAT32, device, 0);
            MlxArray vt = MLX.astype(MLX.reshape(MLX.slice(v, new int[]{i, 0, 0},
                    new int[]{i + 1, nv, dv}, null, device, 0), new int[]{nv, dv}, device, 0),
                    MLX.DTYPE_FLOAT32, device, 0);
            MlxArray gt = MLX.astype(MLX.reshape(MLX.slice(g, new int[]{i, 0},
                    new int[]{i + 1, nv}, null, device, 0), new int[]{nv}, device, 0),
                    MLX.DTYPE_FLOAT32, device, 0);
            MlxArray betat = MLX.astype(MLX.reshape(MLX.slice(beta, new int[]{i, 0},
                    new int[]{i + 1, nv}, null, device, 0), new int[]{nv}, device, 0),
                    MLX.DTYPE_FLOAT32, device, 0);

            MlxArray decayT = wrap(mlx_op_exp(gt, device, 0, MLX.error()));
            MlxArray decayExpanded = MLX.reshape(decayT, new int[]{nv, 1, 1}, device, 0);
            MlxArray stateDecayed = MLX.multiply(state, decayExpanded, device, 0);
            MlxArray ktExpanded = MLX.reshape(kt, new int[]{nk, dk, 1}, device, 0);
            MlxArray kvMem = MLX.sum(MLX.multiply(stateDecayed, ktExpanded, device, 0), 1, true, device, 0);
            MlxArray delta = MLX.multiply(MLX.subtract(vt,
                    MLX.reshape(kvMem, new int[]{nv, dv}, device, 0), device, 0),
                    MLX.reshape(betat, new int[]{nv, 1}, device, 0), device, 0);
            MlxArray stateNext = MLX.add(stateDecayed,
                    MLX.multiply(ktExpanded, MLX.reshape(delta, new int[]{nv, 1, dv}, device, 0), device, 0),
                    device, 0);
            close(state, decayT, decayExpanded, stateDecayed, ktExpanded, kvMem, delta);
            state = stateNext;
            outputs[i] = MLX.reshape(MLX.sum(MLX.multiply(state,
                    MLX.reshape(qt, new int[]{nk, 1, dk}, device, 0), device, 0), 2, true, device, 0),
                    new int[]{nv, dv}, device, 0);
            close(qt, kt, vt, gt, betat);
            } catch (RuntimeException e) {
                throw new IllegalStateException("recurrent step i=" + i + " q=" + safeShape(qScaled)
                        + " k=" + safeShape(kNorm)
                        + " v=" + safeShape(v)
                        + " g=" + safeShape(g)
                        + " beta=" + safeShape(beta)
                        + " aIn=" + safeShape(aIn)
                        + " bIn=" + safeShape(bIn)
                        + " dtBias=" + safeShape(dtBias)
                        + ": " + e.getMessage(), e);
            }
        }
        ssmState[layer] = state;
        close(qScaled, kNorm, v, g, beta);

        MlxArray core = outputs[0];
        for (int i = 1; i < seq; i++) {
            MlxArray stackedOut = MLX.concatenate3(core, outputs[i], null, 0, device, 0);
            close(core, outputs[i]);
            core = stackedOut;
        }
        MlxArray norm = MLX.rmsNorm(core, get(p + "norm.weight"), config.rmsNormEps, device, 0);
        MlxArray gated = MLX.multiply(norm, MLX.multiply(z, MLX.sigmoid(z, device, 0), device, 0), device, 0);
        close(core, z, norm);
        return MLX.reshape(gated, new int[]{seq, valueDim}, device, 0);
    }

    private static String safeShape(MlxArray a) {
        try { return a == null ? "null" : java.util.Arrays.toString(a.shape()); }
        catch (RuntimeException e) { return "ERR:" + MLX.lastError(); }
    }

    private MlxArray l2norm(MlxArray x, double eps) {
        MlxArray sq = MLX.multiply(x, x, device, 0);
        MlxArray sum = MLX.sum(sq, -1, true, device, 0);
        MlxArray rsqrt = wrap(mlx_op_rsqrt(
                MLX.add(sum, MLX.scalar(eps, MLX.DTYPE_FLOAT32), device, 0), device, 0, MLX.error()));
        MlxArray out = MLX.multiply(x, rsqrt, device, 0);
        close(sq, sum, rsqrt);
        return out;
    }

    private MlxArray softplus(MlxArray x) {
        MlxArray e = wrap(mlx_op_exp(x, device, 0, MLX.error()));
        MlxArray one = MLX.scalar(1.0, MLX.DTYPE_FLOAT32);
        MlxArray sum = MLX.add(e, one, device, 0);
        MlxArray out = wrap(mlx_op_log(sum, device, 0, MLX.error()));
        close(e, one, sum);
        return out;
    }

    private MlxArray fullAttention(MlxArray x, String p, int pos, int layer,
                                   MlxArray[] keys, MlxArray[] values) {
        int seq = x.shape()[0];
        int nh = config.numHeads, nkv = config.numKeyValueHeads;
        int hd = config.headDim;

        // Qwen3.5 gated full attention: q_proj [4096, 1024] = 8 heads x (q|gate) x 256;
        // k_proj [512, 1024] = 2 heads x 256; v_proj [512, 1024] = 2 heads x 256.
        MlxArray qAll = MLX.reshape(linear(x, get(p + "q_proj.weight")),
                new int[]{seq, nh, 2, hd}, device, 0);
        MlxArray q = MLX.reshape(MLX.slice(qAll, new int[]{0, 0, 0, 0},
                new int[]{seq, nh, 1, hd}, null, device, 0), new int[]{seq, nh, hd}, device, 0);
        MlxArray qGate = MLX.reshape(MLX.slice(qAll, new int[]{0, 0, 1, 0},
                new int[]{seq, nh, 2, hd}, null, device, 0), new int[]{seq, nh, hd}, device, 0);
        MlxArray qNorm = MLX.rmsNorm(q, get(p + "q_norm.weight"),
                config.rmsNormEps, device, 0);
        MlxArray qGated = MLX.multiply(qNorm, MLX.sigmoid(qGate, device, 0), device, 0);
        close(qAll, q, qGate, qNorm);

        MlxArray k = splitHeads(linear(x, get(p + "k_proj.weight")), nkv, hd, seq);
        MlxArray kNorm = MLX.rmsNorm(k, get(p + "k_norm.weight"), config.rmsNormEps, device, 0);
        MlxArray kGated = kNorm;
        close(k);
        MlxArray v = splitHeads(linear(x, get(p + "v_proj.weight")), nkv, hd, seq);

        MlxArray q4 = wrap(mlx_op_expand_dims(qGated, 0, device, 0, MLX.error()));
        MlxArray k4 = wrap(mlx_op_expand_dims(kGated, 0, device, 0, MLX.error()));
        int ropeDims = hd;
        MlxArray qR = MLX.rope(q4, ropeDims, false, (float) config.ropeTheta, 1.0f, pos, device, 0);
        MlxArray kR = MLX.rope(k4, ropeDims, false, (float) config.ropeTheta, 1.0f, pos, device, 0);
        close(q4, k4, qGated, kGated);
        qR = MLX.reshape(qR, new int[]{seq, nh, hd}, device, 0);
        kR = MLX.reshape(kR, new int[]{seq, nkv, hd}, device, 0);
        MlxArray key, value;
        if (keys[layer] == null) { key = kR; value = v; }
        else {
            MlxArray kk = MLX.concatenate3(keys[layer], kR, null, 1, device, 0);
            MlxArray vv = MLX.concatenate3(values[layer], v, null, 1, device, 0);
            close(keys[layer], values[layer], kR, v);
            key = kk; value = vv;
        }
        keys[layer] = key;
        values[layer] = value;
        MlxArray qa = wrap(mlx_op_expand_dims(qR, 0, device, 0, MLX.error()));
        MlxArray ka = wrap(mlx_op_expand_dims(key, 0, device, 0, MLX.error()));
        MlxArray va = wrap(mlx_op_expand_dims(value, 0, device, 0, MLX.error()));
        MlxArray att = MLX.sdpa(qa, ka, va, (float) Math.pow(hd, -0.5),
                -1, "causal", null, device, 0);
        MlxArray attT = MLX.transpose(att, new int[]{0, 2, 1, 3}, device, 0);
        MlxArray out = MLX.reshape(attT, new int[]{seq, nh * hd}, device, 0);
        close(qR, qa, ka, va, att, attT);
        return out;
    }

    private MlxArray rmsNormLast(MlxArray x, MlxArray weight, float eps) {
        MlxArray sq = MLX.multiply(x, x, device, 0);
        MlxArray var = MLX.mean(sq, -1, true, device, 0);
        MlxArray inv = wrap(mlx_op_rsqrt(MLX.add(var, MLX.scalar(eps, MLX.DTYPE_FLOAT32),
                device, 0), device, 0, MLX.error()));
        MlxArray out = MLX.multiply(MLX.multiply(x, inv, device, 0), weight, device, 0);
        close(sq, var, inv);
        return out;
    }

    private MlxArray splitHeads(MlxArray x, int heads, int headDim, int seq) {
        return MLX.reshape(x, new int[]{seq, heads, headDim}, device, 0);
    }

    private int greedy(MlxArray hidden) {
        MlxArray norm = MLX.rmsNorm(hidden, get(prefix + "norm.weight"), config.rmsNormEps, device, 0);
        MlxArray logits = linear(norm, bundle.has("lm_head.weight") ? get("lm_head.weight") : get(prefix + "embed_tokens.weight"));
        int n = logits.shape()[0];
        int vocab = logits.shape()[1];
        MlxArray last = MLX.slice(logits, new int[]{n - 1, 0},
                new int[]{n, vocab}, null, device, 0);
        int[] ids = last.toIntArray();
        close(norm, logits, last);
        return ids.length > 0 ? ids[0] : config.eosTokenId;
    }

    private MlxArray embedding(int token) {
        MlxArray idx = MLX.fromIntArray(new int[]{token});
        MlxArray out = MLX.take(get(prefix + "embed_tokens.weight"), idx, 0, device, 0);
        idx.close();
        return out;
    }

    private MlxArray linear(MlxArray x, MlxArray weight) {
        MlxArray xf = MLX.astype(x, MLX.DTYPE_FLOAT32, device, 0);
        MlxArray wf = MLX.astype(weight, MLX.DTYPE_FLOAT32, device, 0);
        MlxArray w = MLX.transpose(wf, device, 0);
        MlxArray out = MLX.matmul(xf, w, device, 0);
        close(xf, wf, w);
        return out;
    }

    private static MlxArray wrap(mlx_array p) {
        if (p == null || p.isNull()) throw new IllegalStateException(MLX.lastError());
        return new MlxArray(p);
    }

    private static void close(MlxArray... arrays) { closeAll(arrays); }
    private static void closeAll(MlxArray[] arrays) {
        if (arrays == null) return;
        for (int i = 0; i < arrays.length; i++) {
            if (arrays[i] != null) { arrays[i].close(); arrays[i] = null; }
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("Usage: MlxQwen35GpuStress <modelDir> [prompts] [tokensPerPrompt]");
            System.exit(2);
        }
        Path modelDir = java.nio.file.Paths.get(args[0]);
        int prompts = args.length > 1 ? Integer.parseInt(args[1]) : 20;
        int tokens = args.length > 2 ? Integer.parseInt(args[2]) : 8;
        String[] bank = {
            "你好，请介绍一下你自己。",
            "中国的首都是哪里？",
            "请用一句话解释什么是机器学习。",
            "写一个关于春天的短句。",
            "一加一等于几？",
            "水的化学式是什么？",
            "请列举三种常见的水果。",
            "请解释什么是人工智能。"
        };
        MlxQwen35GpuStress runner = new MlxQwen35GpuStress(modelDir);
        System.out.println("MLX=" + MLX.version() + " device=GPU prompts=" + prompts + " tokens=" + tokens);
        long[] latencies = new long[prompts];
        for (int i = 0; i < prompts; i++) {
            String prompt = bank[i % bank.length];
            long t0 = System.nanoTime();
            String out = runner.generate(prompt, tokens);
            long ms = (System.nanoTime() - t0) / 1_000_000;
            latencies[i] = ms;
            if (i < 5 || i == prompts - 1) {
                System.out.println("[" + i + "] " + ms + " ms  " + prompt + " -> " + out.replace('\n', ' '));
            }
        }
        Arrays.sort(latencies);
        long sum = 0; for (long v : latencies) sum += v;
        System.out.printf("GPU_STRESS_OK prompts=%d tokens=%d mean=%.1f ms p50=%d ms p95=%d ms max=%d ms peakMem=%d%n",
                prompts, tokens, (double) sum / prompts, latencies[prompts / 2],
                latencies[Math.max(0, (int) Math.min(prompts - 1, Math.ceil(prompts * 0.95)) - 1)],
                latencies[prompts - 1], MLX.peakMemory());
    }

    private static final class Config {
        int numLayers, numHeads, numKeyValueHeads, headDim, hiddenSize, fullAttentionInterval;
        int linearConvKernelDim, linearKeyHeadDim, linearNumKeyHeads, linearNumValueHeads, linearValueHeadDim;
        int eosTokenId, imEndTokenId;
        float rmsNormEps;
        double ropeTheta;

        static Config load(Path path) throws Exception {
            String text = new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
            String body = text;
            int textStart = text.indexOf("\"text_config\"");
            if (textStart >= 0) {
                int open = text.indexOf('{', textStart);
                body = text.substring(open, findMatchingBrace(text, open) + 1);
            }
            Config c = new Config();
            c.numLayers = intField(body, "num_hidden_layers");
            c.numHeads = intField(body, "num_attention_heads");
            c.numKeyValueHeads = intField(body, "num_key_value_heads");
            c.headDim = intField(body, "head_dim");
            c.hiddenSize = intField(body, "hidden_size");
            c.fullAttentionInterval = intField(body, "full_attention_interval");
            c.linearConvKernelDim = intField(body, "linear_conv_kernel_dim");
            c.linearKeyHeadDim = intField(body, "linear_key_head_dim");
            c.linearNumKeyHeads = intField(body, "linear_num_key_heads");
            c.linearNumValueHeads = intField(body, "linear_num_value_heads");
            c.linearValueHeadDim = intField(body, "linear_value_head_dim");
            c.eosTokenId = intField(body, "eos_token_id");
            c.imEndTokenId = 151645;
            c.rmsNormEps = (float) doubleField(body, "rms_norm_eps");
            c.ropeTheta = body.contains("rope_theta") ? doubleField(body, "rope_theta") : 10000000.0;
            return c;
        }
        private static int intField(String j, String k) { return (int) doubleField(j, k); }
        private static double doubleField(String j, String k) {
            Matcher m = Pattern.compile("\"" + k + "\"\\s*:\\s*(-?[0-9.eE+-]+)").matcher(j);
            if (!m.find()) throw new IllegalArgumentException("missing config field: " + k);
            return Double.parseDouble(m.group(1));
        }
        private static int findMatchingBrace(String s, int start) {
            int depth = 0; boolean in = false, esc = false;
            for (int i = start; i < s.length(); i++) {
                char c = s.charAt(i);
                if (in) {
                    if (esc) esc = false; else if (c == '\\') esc = true; else if (c == '"') in = false;
                } else if (c == '"') in = true;
                else if (c == '{') depth++;
                else if (c == '}' && --depth == 0) return i;
            }
            throw new IllegalArgumentException("unbalanced JSON object");
        }
    }

    private static final class BpeTokenizer {
        private final Map<String, Integer> vocab = new HashMap<>();
        private final Map<String, Integer> merges = new HashMap<>();
        private final Map<String, Integer> specialTokens = new HashMap<>();
        private final Map<Integer, String> idToByte = new HashMap<>();
        private final Set<Integer> specialIds = new HashSet<>();

        BpeTokenizer(Path path) throws Exception {
            String text = new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
            for (int i = 0; i < BYTE_CHARS.length; i++) {
                vocab.put(BYTE_CHARS[i], i);
                idToByte.put(i, BYTE_CHARS[i]);
            }
            int vocabStart = text.indexOf("\"vocab\"");
            int vocabOpen = text.indexOf('{', vocabStart);
            int vocabClose = text.indexOf("\"merges\"", vocabOpen);
            Matcher entry = Pattern.compile("\"((?:\\\\.|[^\"\\\\])+)\"\\s*:\\s*(\\d+)")
                    .matcher(text.substring(vocabOpen, vocabClose));
            while (entry.find()) {
                String token = unescape(entry.group(1));
                int id = Integer.parseInt(entry.group(2));
                vocab.put(token, id);
                idToByte.put(id, token);
            }
            int mergesStart = text.indexOf("\"merges\"");
            int mergesOpen = text.indexOf('[', mergesStart);
            int mergesEnd = findMatchingBracket(text, mergesOpen);
            Matcher pair = Pattern.compile("\\[\\s*\"((?:\\\\.|[^\"\\\\])+)\"\\s*,\\s*\"((?:\\\\.|[^\"\\\\])+)\"\\s*\\]")
                    .matcher(text.substring(mergesOpen, mergesEnd + 1));
            int rank = 0;
            while (pair.find()) {
                merges.put(unescape(pair.group(1)) + "\u0000" + unescape(pair.group(2)), rank++);
            }
            Matcher added = Pattern.compile("\\{\\s*\"id\"\\s*:\\s*(\\d+)\\s*,\\s*\"content\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])+)\"")
                    .matcher(text);
            while (added.find()) {
                String token = unescape(added.group(2));
                int id = Integer.parseInt(added.group(1));
                specialTokens.put(token, id);
                specialIds.add(id);
                idToByte.put(id, token);
            }
        }

        int[] encode(String text) {
            List<Integer> out = new ArrayList<>();
            out.add(specialTokens.get("<|im_start|>"));
            out.add(vocab.get("user"));
            out.addAll(bpe("\n"));
            for (String piece : splitSpecial(text)) {
                if (specialTokens.containsKey(piece)) { out.add(specialTokens.get(piece)); continue; }
                for (String chunk : splitChunk(piece)) out.addAll(bpe(chunk));
            }
            out.add(specialTokens.get("<|im_end|>"));
            out.addAll(bpe("\n"));
            out.add(specialTokens.get("<|im_start|>"));
            out.add(vocab.get("assistant"));
            out.addAll(bpe("\n"));
            int[] result = new int[out.size()];
            for (int i = 0; i < result.length; i++) result[i] = out.get(i);
            return result;
        }

        String decode(int[] ids) {
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
            for (int id : ids) {
                if (specialIds.contains(id)) continue;
                String token = idToByte.get(id);
                if (token == null) continue;
                for (int i = 0; i < token.length(); i++) {
                    int cp = token.codePointAt(i);
                    if (cp < GPT2_BYTE_DECODER.length && GPT2_BYTE_DECODER[cp] != 0) out.write(GPT2_BYTE_DECODER[cp]);
                    i += Character.charCount(cp) - 1;
                }
            }
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        }

        private List<String> splitSpecial(String text) {
            List<String> out = new ArrayList<>();
            int pos = 0;
            while (pos < text.length()) {
                int start = -1, end = -1;
                for (String token : specialTokens.keySet()) {
                    int i = text.indexOf(token, pos);
                    if (i >= 0 && (start < 0 || i < start)) { start = i; end = i + token.length(); }
                }
                if (start < 0) { out.add(text.substring(pos)); break; }
                if (start > pos) out.add(text.substring(pos, start));
                out.add(text.substring(start, end));
                pos = end;
            }
            return out;
        }

        private List<Integer> bpe(String chunk) {
            List<String> parts = new ArrayList<>();
            for (byte b : chunk.getBytes(StandardCharsets.UTF_8)) parts.add(BYTE_CHARS[b & 0xff]);
            while (parts.size() > 1) {
                int bestRank = Integer.MAX_VALUE, bestIndex = -1;
                for (int i = 0; i + 1 < parts.size(); i++) {
                    Integer rank = merges.get(parts.get(i) + "\u0000" + parts.get(i + 1));
                    if (rank != null && rank < bestRank) { bestRank = rank; bestIndex = i; }
                }
                if (bestIndex < 0) break;
                String merged = parts.get(bestIndex) + parts.get(bestIndex + 1);
                if (!vocab.containsKey(merged)) break;
                parts.set(bestIndex, merged);
                parts.remove(bestIndex + 1);
            }
            List<Integer> out = new ArrayList<>();
            for (String part : parts) {
                Integer id = vocab.get(part);
                if (id == null) throw new IllegalArgumentException("token not in vocab: " + part);
                out.add(id);
            }
            return out;
        }
    }

    private static int findMatchingBracket(String s, int start) {
        int depth = 0; boolean in = false, esc = false;
        for (int i = start; i < s.length(); i++) {
            char c = s.charAt(i);
            if (in) {
                if (esc) esc = false; else if (c == '\\') esc = true; else if (c == '"') in = false;
            } else if (c == '"') in = true;
            else if (c == '[') depth++;
            else if (c == ']' && --depth == 0) return i;
        }
        throw new IllegalArgumentException("unbalanced JSON array");
    }

    private static List<String> splitChunk(String text) {
        List<String> out = new ArrayList<>();
        Matcher m = CHUNK_PATTERN.matcher(text);
        while (m.find()) out.add(m.group());
        return out;
    }

    private static String[] buildByteChars() {
        boolean[] printable = new boolean[256];
        int[] extra = new int[256];
        int n = 0;
        for (int b = 33; b <= 126; b++) printable[b] = true;
        for (int b = 161; b <= 172; b++) printable[b] = true;
        for (int b = 174; b <= 255; b++) printable[b] = true;
        for (int b = 0; b < 256; b++) if (!printable[b]) extra[b] = 256 + n++;
        String[] out = new String[256];
        for (int b = 0; b < 256; b++) out[b] = Character.toString((char) (printable[b] ? b : extra[b]));
        return out;
    }

    private static int[] buildByteDecoder() {
        int[] decoder = new int[512];
        String[] chars = buildByteChars();
        for (int b = 0; b < 256; b++) decoder[(int) chars[b].charAt(0)] = b;
        return decoder;
    }

    private static String unescape(String s) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c != '\\' || i + 1 >= s.length()) { out.append(c); continue; }
            char n = s.charAt(++i);
            switch (n) {
                case 'n': out.append('\n'); break;
                case 'r': out.append('\r'); break;
                case 't': out.append('\t'); break;
                case 'b': out.append('\b'); break;
                case 'f': out.append('\f'); break;
                case 'u':
                    if (i + 4 < s.length()) { out.append((char) Integer.parseInt(s.substring(i + 1, i + 5), 16)); i += 4; }
                    break;
                default: out.append(n);
            }
        }
        return out.toString();
    }
}
