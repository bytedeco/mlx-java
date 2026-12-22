package org.bytedeco.mlx;

import org.bytedeco.javacpp.Loader;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Minimal Qwen3 inference runner using the generated MLX JavaCPP bindings. */
public final class QwenMlx {
    static {
        Loader.load(org.bytedeco.mlx.presets.mlx.class);
        if (Integer.getInteger("mlx.device", MLX.DEVICE_GPU) == MLX.DEVICE_GPU) {
            MLX.setCacheLimit(128L * 1024 * 1024);
        }
    }

    private static final Pattern CHUNK_PATTERN = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+");
    private static final String[] BYTE_CHARS = buildByteChars();
    private static final int[] GPT2_BYTE_DECODER = buildByteDecoder();

    private final Config config;
    private final BpeTokenizer tokenizer;
    private final MlxHandle weights;
    private final Map<String, MlxArray> tensors = new HashMap<>();
    private final int device = Integer.getInteger("mlx.device", MLX.DEVICE_GPU);

    public QwenMlx(Path modelDir) throws IOException {
        this.config = Config.load(modelDir.resolve("config.json"));
        this.tokenizer = new BpeTokenizer(modelDir.resolve("tokenizer.json"));
        this.weights = MLX.loadSafetensorsBundle(modelDir.resolve("model.safetensors").toString(), device, 0);
        for (int layer = 0; layer < config.numLayers; layer++) {
            MlxArray normed = null;
        String prefix = "model.layers." + layer + ".";
            get(prefix + "input_layernorm.weight");
            get(prefix + "post_attention_layernorm.weight");
            get(prefix + "self_attn.q_proj.weight");
            get(prefix + "self_attn.k_proj.weight");
            get(prefix + "self_attn.v_proj.weight");
            get(prefix + "self_attn.o_proj.weight");
            get(prefix + "mlp.gate_proj.weight");
            get(prefix + "mlp.up_proj.weight");
            get(prefix + "mlp.down_proj.weight");
        }
        get("model.norm.weight");
        get("model.embed_tokens.weight");
        if (!weights.has("lm_head.weight")) get("model.embed_tokens.weight");
    }

    private MlxArray get(String name) {
        return tensors.computeIfAbsent(name, n -> {
            if (weights.has(n)) return weights.get(n, device, 0);
            throw new IllegalArgumentException("missing tensor: " + n);
        });
    }

    private MlxArray getOutputProjection() {
        return weights.has("lm_head.weight") ? get("lm_head.weight") : get("model.embed_tokens.weight");
    }

    public String generate(String prompt, int maxNewTokens, float temperature) {
        MLX.clearCache();
        int[] promptTokens = tokenizer.encode(prompt);
        int[] generated = new int[Math.max(1, maxNewTokens)];
        int count = 0;

        MlxArray[] keys = new MlxArray[config.numLayers];
        MlxArray[] values = new MlxArray[config.numLayers];
        MlxArray hidden = null;
        try {
            for (int pos = 0; pos < promptTokens.length; pos++) {
                hidden = embedding(promptTokens[pos]);
                hidden = forwardLayers(hidden, pos, keys, values);
            }
            for (int step = 0; step < maxNewTokens && hidden != null; step++) {

                int position = promptTokens.length - 1 + step;
                int next = nextToken(hidden, temperature);
                if (next == config.eosTokenId || next == config.imEndTokenId) break;
                generated[count++] = next;
                if (step + 1 >= maxNewTokens) break;
                hidden = embedding(next);
                hidden = forwardLayers(hidden, position + 1, keys, values);
            }
            String text = tokenizer.decode(Arrays.copyOf(generated, count));
            int thinkEnd = text.indexOf("</think>");
            if (thinkEnd >= 0) return text.substring(thinkEnd + "</think>".length()).trim();
            return text.trim();
        } finally {
            close(keys);
            close(values);
            MLX.clearCache();
        }
    }

    private MlxArray forwardLayers(MlxArray hidden, int pos, MlxArray[] keys, MlxArray[] values) {
        for (int layer = 0; layer < config.numLayers; layer++) {
            MlxArray[] kv = attentionLayer(hidden, layer, pos, keys[layer], values[layer]);
            hidden = kv[0];
            keys[layer] = kv[1];
            values[layer] = kv[2];
        }
        return hidden;
    }

    private int nextToken(MlxArray hidden, float temperature) {
        MlxArray normalized = MLX.rmsNorm(hidden, get("model.norm.weight"), config.rmsNormEps, device, 0);
        MlxArray logits = linear(normalized, getOutputProjection());
        MlxArray last = sliceLast(logits);
        int next = sampledToken(last, temperature)[0];
        close(normalized);
        close(logits);
        close(last);
        MLX.clearCache();
        return next;
    }

    private MlxArray embedding(int token) {
        MlxArray indices = MLX.fromIntArray(new int[]{token});
        MlxArray result = MLX.take(get("model.embed_tokens.weight"), indices, 0, device, 0);
        indices.close();
        return result;
    }

    private MlxArray[] attentionLayer(MlxArray hidden, int layer, int pos,
                                       MlxArray oldKey, MlxArray oldValue) {
        String prefix = "model.layers." + layer + ".";
        MlxArray normed = MLX.rmsNorm(hidden, get(prefix + "input_layernorm.weight"),
                config.rmsNormEps, device, 0);

        MlxArray q = linear(normed, get(prefix + "self_attn.q_proj.weight"));
        MlxArray k = linear(normed, get(prefix + "self_attn.k_proj.weight"));
        MlxArray v = linear(normed, get(prefix + "self_attn.v_proj.weight"));
        close(normed);

        int seqLen = q.shape()[0];
        MlxArray qRaw = q, kRaw = k, vRaw = v;
        q = splitHeads(qRaw, config.numHeads, seqLen);
        k = splitHeads(kRaw, config.numKeyValueHeads, seqLen);
        v = splitHeads(vRaw, config.numKeyValueHeads, seqLen);
        close(qRaw); close(kRaw); close(vRaw);

        MlxArray qNorm = q, kNorm = k;
        q = MLX.rmsNorm(qNorm, get(prefix + "self_attn.q_norm.weight"), config.rmsNormEps, device, 0);
        k = MLX.rmsNorm(kNorm, get(prefix + "self_attn.k_norm.weight"), config.rmsNormEps, device, 0);
        close(qNorm); close(kNorm);

        MlxArray qRot = q, kRot = k;
        q = rotate(qRot, pos, seqLen);
        k = rotate(kRot, pos, seqLen);
        close(qRot); close(kRot);

        MlxArray key;
        MlxArray value;
        if (oldKey == null) { key = k; value = v; }
        else {
            key = MLX.concatenate3(oldKey, k, null, 2, device, 0);
            value = MLX.concatenate3(oldValue, v, null, 2, device, 0);
            close(oldKey); close(oldValue); close(k); close(v);
        }
        MlxArray attended = MLX.sdpa(q, key, value, (float) Math.pow(config.headDim, -0.5),
                -1, "", null, device, 0);
        MlxArray attendedT = MLX.transpose(attended, new int[]{0, 2, 1, 3}, device, 0);
        attended = MLX.reshape(attendedT, new int[]{1, seqLen, config.numHeads * config.headDim}, device, 0);
        close(attendedT);
        MlxArray projected = linear(attended, get(prefix + "self_attn.o_proj.weight"));
        close(q); close(attended);

        MlxArray residual = MLX.add(hidden, projected, device, 0);
        close(hidden); close(projected);
        MlxArray normed2 = MLX.rmsNorm(residual, get(prefix + "post_attention_layernorm.weight"),
                config.rmsNormEps, device, 0);
        MlxArray gate = linear(normed2, get(prefix + "mlp.gate_proj.weight"));
        MlxArray up = linear(normed2, get(prefix + "mlp.up_proj.weight"));
        MlxArray gateSigmoid = MLX.sigmoid(gate, device, 0);
        MlxArray gated = MLX.multiply(gate, gateSigmoid, device, 0);
        MlxArray activated = MLX.multiply(gated, up, device, 0);
        MlxArray down = linear(activated, get(prefix + "mlp.down_proj.weight"));
        MlxArray output = MLX.add(residual, down, device, 0);
        close(normed2); close(gate); close(gateSigmoid); close(gated); close(up); close(activated); close(down); close(residual);
        return new MlxArray[]{output, key, value};
    }

    /** [1, seqLen, heads * headDim] -> [1, heads, seqLen, headDim], the layout MLX SDPA expects. */
    private MlxArray splitHeads(MlxArray x, int heads, int seqLen) {
        return MLX.reshape(x, new int[]{1, heads, seqLen, config.headDim}, device, 0);
    }


    private MlxArray rotate(MlxArray x, int position, int seqLen) {
        return MLX.rope(x, config.headDim, false, (float) config.ropeTheta, 1.0f,
                position, device, 0);
    }

    private MlxArray linear(MlxArray x, MlxArray weight) {
        MlxArray xf = MLX.astype(x, MLX.DTYPE_FLOAT32, device, 0);
        MlxArray wf = MLX.astype(weight, MLX.DTYPE_FLOAT32, device, 0);
        MlxArray w = MLX.transpose(wf, device, 0);
        MlxArray result = MLX.matmul(xf, w, device, 0);
        close(xf); close(wf); close(w);
        return result;
    }

    private MlxArray sliceLast(MlxArray logits) {
        int[] shape = logits.shape();
        int[] start = new int[shape.length];
        int[] end = shape.clone();
        start[shape.length - 2] = shape[shape.length - 2] - 1;
        MlxArray sliced = MLX.slice(logits, start, end, null, device, 0);
        return MLX.reshape(sliced, new int[]{shape[shape.length - 1]}, device, 0);
    }

    private static int[] sampledToken(MlxArray logits, float temperature) {
        MLX.eval(logits);
        float[] values = logits.toFloatArray();
        int best = 0;
        float bestValue = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < values.length; i++) {
            if (values[i] > bestValue) { bestValue = values[i]; best = i; }
        }
        return new int[]{best};
    }

    private static void close(MlxArray... arrays) {
        for (MlxArray a : arrays) if (a != null) a.close();
    }

    public void close() {
        close(tensors.values().toArray(new MlxArray[0]));
        weights.close();
        MLX.clearCache();
    }

    private static final class Config {
        int hiddenSize, numHeads, numKeyValueHeads, headDim, numLayers, eosTokenId, imEndTokenId, seqLen;
        float rmsNormEps;
        double ropeTheta;

        static Config load(Path path) throws IOException {
            String text = new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
            Config c = new Config();
            c.hiddenSize = intField(text, "hidden_size");
            c.numHeads = intField(text, "num_attention_heads");
            c.numKeyValueHeads = intField(text, "num_key_value_heads");
            c.headDim = intField(text, "head_dim");
            c.numLayers = intField(text, "num_hidden_layers");
            c.eosTokenId = intField(text, "eos_token_id");
            c.imEndTokenId = 151645;
            c.rmsNormEps = (float) doubleField(text, "rms_norm_eps");
            c.ropeTheta = doubleField(text, "rope_theta");
            return c;
        }

        private static int intField(String json, String key) {
            return (int) doubleField(json, key);
        }

        private static double doubleField(String json, String key) {
            Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*(-?[0-9.eE+-]+)").matcher(json);
            if (!m.find()) throw new IllegalArgumentException("missing config field: " + key);
            return Double.parseDouble(m.group(1));
        }
    }

    private static final class BpeTokenizer {
        private final Map<String, Integer> vocab = new HashMap<>();
        private final Map<String, Integer> merges = new HashMap<>();
        private final Map<String, Integer> specialTokens = new HashMap<>();
        private final Map<Integer, String> idToByte = new HashMap<>();
        private final java.util.Set<Integer> specialIds = new java.util.HashSet<>();

        BpeTokenizer(Path path) throws IOException {
            String text = new String(Files.readAllBytes(path), StandardCharsets.UTF_8);
            for (int i = 0; i < BYTE_CHARS.length; i++) {
                String token = BYTE_CHARS[i];
                vocab.put(token, i);
                idToByte.put(i, token);
            }

            int vocabStart = text.indexOf("\"vocab\"");
            int vocabOpen = text.indexOf('{', vocabStart);
            int vocabClose = text.indexOf("\"merges\"", vocabOpen);
            String vocabJson = text.substring(vocabOpen, vocabClose);
            Matcher entry = Pattern.compile("\"((?:\\\\.|[^\"\\\\])+)\"\\s*:\\s*(\\d+)").matcher(vocabJson);
            while (entry.find()) {
                String token = unescape(entry.group(1));
                int id = Integer.parseInt(entry.group(2));
                vocab.put(token, id);
                idToByte.put(id, token);
            }
            int mergesStart = text.indexOf("\"merges\"");
            int mergesOpen = text.indexOf('[', mergesStart);
            int mergesEnd = findMatchingBracket(text, mergesOpen);
            String mergesJson = text.substring(mergesOpen, mergesEnd + 1);
            Matcher pair = Pattern.compile("\\[\\s*\"((?:\\\\.|[^\"\\\\])+)\"\\s*,\\s*\"((?:\\\\.|[^\"\\\\])+)\"\\s*\\]").matcher(mergesJson);
            int rank = 0;
            while (pair.find()) {
                String key = unescape(pair.group(1)) + "\u0000" + unescape(pair.group(2));
                merges.put(key, rank++);
            }
            Matcher added = Pattern.compile("\\{\\s*\"id\"\\s*:\\s*(\\d+)\\s*,\\s*\"content\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])+)\"").matcher(text);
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
            Integer imStart = specialTokens.get("<|im_start|>");
            if (imStart == null) throw new IllegalStateException("im_start token missing");
            Integer user = vocab.get("user");
            if (user == null) throw new IllegalStateException("user token missing");
            out.add(imStart);
            out.add(user);
            out.addAll(bpe("\n"));
            for (String piece : splitSpecial(text)) {
                if (specialTokens.containsKey(piece)) {
                    out.add(specialTokens.get(piece));
                    continue;
                }
                for (String chunk : splitChunk(piece)) out.addAll(bpe(chunk));
            }
            Integer imEnd = specialTokens.get("<|im_end|>");
            if (imEnd == null) throw new IllegalStateException("im_end token missing");
            Integer assistant = vocab.get("assistant");
            if (assistant == null) throw new IllegalStateException("assistant token missing");
            out.add(imEnd);
            out.addAll(bpe("\n"));
            out.add(imStart);
            out.add(assistant);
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
                    if (cp < GPT2_BYTE_DECODER.length && GPT2_BYTE_DECODER[cp] != 0) {
                        out.write(GPT2_BYTE_DECODER[cp]);
                    }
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
            for (byte b : chunk.getBytes(StandardCharsets.UTF_8)) {
                parts.add(BYTE_CHARS[b & 0xff]);
            }
            while (parts.size() > 1) {
                int bestRank = Integer.MAX_VALUE;
                int bestIndex = -1;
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

    private static int findMatchingBracket(String text, int start) {
        int depth = 0;
        boolean inString = false;
        boolean escaped = false;
        for (int i = start; i < text.length(); i++) {
            char c = text.charAt(i);
            if (inString) {
                if (escaped) escaped = false;
                else if (c == '\\') escaped = true;
                else if (c == '"') inString = false;
            } else if (c == '"') {
                inString = true;
            } else if (c == '[') {
                depth++;
            } else if (c == ']') {
                if (--depth == 0) return i;
            }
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
        boolean[] isPrintable = new boolean[256];
        int[] extra = new int[256];
        int n = 0;
        for (int b = 33; b <= 126; b++) isPrintable[b] = true;
        for (int b = 161; b <= 172; b++) isPrintable[b] = true;
        for (int b = 174; b <= 255; b++) isPrintable[b] = true;
        for (int b = 0; b < 256; b++) if (!isPrintable[b]) extra[b] = 256 + n++;
        String[] out = new String[256];
        for (int b = 0; b < 256; b++) {
            out[b] = Character.toString((char) (isPrintable[b] ? b : extra[b]));
        }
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
                    if (i + 4 < s.length()) {
                        out.append((char) Integer.parseInt(s.substring(i + 1, i + 5), 16));
                        i += 4;
                    }
                    break;
                default: out.append(n);
            }
        }
        return out.toString();
    }
}
