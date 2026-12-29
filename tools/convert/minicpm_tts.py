"""Offline MiniCPM-o 5.5 TTS + Token2wav (Flow DiT + HiFT + voice prompts) converter."""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import Model, Parameter
from .sources.logical import array_source
from .sources.safetensors import SafetensorsSource, tensor_source

_HEAD_CODE_PAD_ALIGN = 64


def _round_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _fold_weight_norm(original0: torch.Tensor, original1: torch.Tensor) -> torch.Tensor:
    g = original0.float()
    v = original1.float()
    dims = tuple(d for d in range(v.ndim) if g.shape[d] == 1)
    norm = v.norm(dim=dims, keepdim=True).clamp_min(1e-12)
    return g * (v / norm)


def _slaney_mel_filterbank(
    sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None
) -> np.ndarray:
    """Exact Slaney mel filterbank matching librosa.filters.mel(norm='slaney', htk=False)."""
    if fmax is None:
        fmax = sr / 2.0
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        mel = (hz - f_min) / f_sp
        return np.where(
            hz >= min_log_hz,
            min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep,
            mel,
        )

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        hz = f_min + f_sp * mel
        return np.where(
            mel >= min_log_mel,
            min_log_hz * np.exp(logstep * (mel - min_log_mel)),
            hz,
        )

    fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    mel_f = mel_to_hz(
        np.linspace(
            float(hz_to_mel(np.array([fmin]))[0]),
            float(hz_to_mel(np.array([fmax]))[0]),
            n_mels + 2,
            dtype=np.float64,
        )
    )
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def _kaldi_fbank_80(wav_16k: np.ndarray) -> np.ndarray:
    """Exact Kaldi 80-bin fbank (16 kHz, 25ms/10ms, Povey window, preemphasis=0.97, HTK mel)."""
    sr = 16000
    frame_len = 400
    frame_shift = 160
    n_fft = 512
    n_mels = 80
    low_freq = 20.0
    high_freq = sr / 2.0
    preemph = 0.97

    x = wav_16k.astype(np.float64)
    if len(x) < frame_len:
        raise ValueError("reference voice audio must be at least 25ms at 16 kHz")
    num_frames = 1 + (len(x) - frame_len) // frame_shift
    idx = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * frame_shift
    frames = x[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - preemph * prev
    n = np.arange(frame_len, dtype=np.float64)
    window = np.power(0.5 - 0.5 * np.cos(2.0 * math.pi * n / (frame_len - 1)), 0.85)
    frames *= window[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = spec.real**2 + spec.imag**2

    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high_freq / 700.0)
    mel_delta = (mel_high - mel_low) / (n_mels + 1)
    fft_bin_width = sr / n_fft
    bins_mel = 1127.0 * np.log(
        1.0 + (np.arange(n_fft // 2, dtype=np.float64) * fft_bin_width) / 700.0
    )
    fb = np.zeros((n_fft // 2 + 1, n_mels), dtype=np.float64)
    for m in range(n_mels):
        left = mel_low + m * mel_delta
        center = mel_low + (m + 1) * mel_delta
        right = mel_low + (m + 2) * mel_delta
        up = (bins_mel - left) / (center - left)
        down = (right - bins_mel) / (right - center)
        fb[: n_fft // 2, m] = np.maximum(0.0, np.minimum(up, down))
    mel_e = np.maximum(power @ fb, np.finfo(np.float32).eps)
    return np.log(mel_e).astype(np.float32)


def extract_voice_prompt(
    wav_path: Path, t2w_dir: Path
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline voice prompt extraction using ONNX speech_tokenizer + campplus + 24 kHz mel."""
    try:
        import onnxruntime as ort
        import scipy.signal
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "Converting MiniCPM-o TTS voice prompts requires onnxruntime, scipy, and soundfile"
        ) from exc

    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)

    def resample(arr: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr:
            return arr.astype(np.float32)
        g = math.gcd(orig_sr, target_sr)
        return scipy.signal.resample_poly(
            arr.astype(np.float64), target_sr // g, orig_sr // g
        ).astype(np.float32)

    wav_16k = resample(wav, sr, 16000)
    wav_24k = resample(wav, sr, 24000)

    # 1. Whisper 128-bin log-mel -> speech_tokenizer_v2_25hz.onnx
    w_t = torch.from_numpy(wav_16k)
    win400 = torch.hann_window(400)
    stft = torch.stft(w_t, 400, 160, window=win400, return_complex=True)
    mag2 = stft[..., :-1].abs() ** 2
    mel128 = torch.from_numpy(_slaney_mel_filterbank(16000, 400, 128)) @ mag2
    log_mel = torch.clamp(mel128, min=1e-10).log10()
    log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)
    log_mel = (log_mel + 4.0) / 4.0
    s3_sess = ort.InferenceSession(
        str(t2w_dir / "speech_tokenizer_v2_25hz.onnx"),
        providers=["CPUExecutionProvider"],
    )
    feats = log_mel.unsqueeze(0).numpy().astype(np.float32)
    feats_len = np.array([feats.shape[2]], dtype=np.int32)
    prompt_tokens_np = s3_sess.run(None, {"feats": feats, "feats_length": feats_len})[0][
        0
    ].astype(np.int32)

    # 2. Kaldi 80-bin fbank -> campplus.onnx
    fbank = _kaldi_fbank_80(wav_16k)
    fbank = fbank - fbank.mean(axis=0, keepdims=True)
    cp_sess = ort.InferenceSession(
        str(t2w_dir / "campplus.onnx"), providers=["CPUExecutionProvider"]
    )
    spk_emb_np = cp_sess.run(None, {"input": fbank[None, :, :]})[0][0].astype(np.float32)

    # 3. 24 kHz 80-bin Slaney mel (n_fft=1920, hop=480, fmax=8000, center=False)
    y24 = F.pad(torch.from_numpy(wav_24k).unsqueeze(0).unsqueeze(0), (720, 720), mode="reflect").squeeze(1)
    stft24 = torch.view_as_real(
        torch.stft(
            y24,
            1920,
            hop_length=480,
            win_length=1920,
            window=torch.hann_window(1920),
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
    )
    mag24 = torch.sqrt(stft24.pow(2).sum(-1) + 1e-9)
    mel80_fb = torch.from_numpy(_slaney_mel_filterbank(24000, 1920, 80, fmin=0.0, fmax=8000.0))
    prompt_mel = torch.log(torch.clamp(torch.matmul(mel80_fb, mag24), min=1e-5))
    prompt_mel = prompt_mel.transpose(1, 2).contiguous()  # [1, T_mel, 80]
    target_len = len(prompt_tokens_np) * 2
    pad_right = target_len - prompt_mel.shape[1]
    if pad_right > 0:
        prompt_mel = F.pad(prompt_mel, (0, 0, 0, pad_right), mode="replicate")
    elif pad_right < 0:
        prompt_mel = prompt_mel[:, :target_len, :]

    return (
        torch.from_numpy(prompt_tokens_np).contiguous(),
        prompt_mel.squeeze(0).contiguous().float(),
        torch.from_numpy(spk_emb_np).contiguous().float(),
    )


def discover_voices(
    model_root: Path, voice_overrides: Mapping[str, Path] | None = None
) -> dict[str, Path]:
    if voice_overrides:
        return {k: Path(v) for k, v in voice_overrides.items()}
    assets = model_root / "assets"
    found: dict[str, Path] = {}
    for name, fname in (("zh", "ref_audio_zh.wav"), ("en", "ref_audio_en.wav")):
        cand = assets / fname
        if cand.is_file():
            found[name] = cand
    return found


def tts_config(raw: Mapping, text: Mapping, voice_names: list[str]) -> dict:
    tc = raw.get("tts_config")
    if not isinstance(tc, Mapping):
        raise ValueError("tts component requires tts_config in source config.json")
    num_audio = int(tc.get("num_audio_tokens", 6562))
    padded_audio = _round_up(num_audio, _HEAD_CODE_PAD_ALIGN)
    return {
        "model_type": str(tc.get("model_type", "minicpmtts")),
        "hidden_size": int(tc.get("hidden_size", 768)),
        "intermediate_size": int(tc.get("intermediate_size", 3072)),
        "num_hidden_layers": int(tc.get("num_hidden_layers", 20)),
        "num_attention_heads": int(tc.get("num_attention_heads", 12)),
        "num_key_value_heads": int(tc.get("num_key_value_heads", 12)),
        "max_position_embeddings": int(tc.get("max_position_embeddings", 4096)),
        "rms_norm_eps": float(tc.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(tc.get("rope_theta", 10000.0)),
        "llm_dim": int(tc.get("llm_dim", text["hidden_size"])),
        "num_text_tokens": int(tc.get("num_text_tokens", 248144)),
        "num_audio_tokens": num_audio,
        "padded_audio_tokens": padded_audio,
        "audio_bos_token_id": int(tc.get("audio_bos_token_id", 248100)),
        "text_eos_token_id": int(tc.get("text_eos_token_id", 248101)),
        "tts_bos_token_id": int(tc.get("audio_bos_token_id", 248100)),
        "tts_eos_token_id": int(tc.get("text_eos_token_id", 248101)),
        "sample_rate": 24000,
        "flow_n_timesteps": 10,
        "flow_cfg_rate": 0.7,
        "flow_encoder_layers": 6,
        "flow_up_encoder_layers": 4,
        "flow_dit_depth": 16,
        "voices": list(voice_names),
        "default_voice": voice_names[0] if voice_names else "",
    }


def add_minicpm_tts(
    model: Model,
    base: SafetensorsSource,
    cfg: Mapping,
    *,
    voice_paths: Mapping[str, Path],
) -> None:
    """Populate the 'tts' component with 20L Llama, Flow DiT, HiFT, and embedded voice prompts."""
    h = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    llm_dim = int(cfg["llm_dim"])
    n_text = int(cfg["num_text_tokens"])
    n_audio = int(cfg["num_audio_tokens"])
    padded_audio = int(cfg["padded_audio_tokens"])

    def put_tensor(name: str, tensor: torch.Tensor, fmt: str) -> None:
        t = tensor.detach().cpu().contiguous()
        model.add(
            Parameter(
                name,
                tuple(t.shape),
                array_source(t, name),
                direct_format=fmt,
                residency="tts",
            )
        )

    def read_base(key: str) -> torch.Tensor:
        info = base.describe(key)
        ref = tensor_source(base, key, info.shape)
        return ref.values().reshape(info.shape)

    # 1. TTS 20-layer Llama (BF16)
    put_tensor("tts/emb_text", read_base("tts.emb_text.weight").to(torch.bfloat16), "bf16")
    put_tensor("tts/emb_code", read_base("tts.emb_code.0.weight").to(torch.bfloat16), "bf16")
    for role, key in (
        ("linear1", "tts.projector_semantic.linear1.weight"),
        ("linear1_bias", "tts.projector_semantic.linear1.bias"),
        ("linear2", "tts.projector_semantic.linear2.weight"),
        ("linear2_bias", "tts.projector_semantic.linear2.bias"),
    ):
        put_tensor(f"tts/projector/{role}", read_base(key).to(torch.bfloat16), "bf16")

    for i in range(n_layers):
        sp = f"tts.model.layers.{i}."
        dp = f"tts/layers/{i}/"
        put_tensor(dp + "input_norm", read_base(sp + "input_layernorm.weight").to(torch.bfloat16), "bf16")
        put_tensor(dp + "post_attn_norm", read_base(sp + "post_attention_layernorm.weight").to(torch.bfloat16), "bf16")
        qkv = torch.cat(
            [
                read_base(sp + "self_attn.q_proj.weight"),
                read_base(sp + "self_attn.k_proj.weight"),
                read_base(sp + "self_attn.v_proj.weight"),
            ],
            dim=0,
        ).to(torch.bfloat16)
        put_tensor(dp + "attention/qkv", qkv, "bf16")
        put_tensor(dp + "attention/output", read_base(sp + "self_attn.o_proj.weight").to(torch.bfloat16), "bf16")
        gu = torch.cat(
            [read_base(sp + "mlp.gate_proj.weight"), read_base(sp + "mlp.up_proj.weight")],
            dim=0,
        ).to(torch.bfloat16)
        put_tensor(dp + "mlp/gate_up", gu, "bf16")
        put_tensor(dp + "mlp/down", read_base(sp + "mlp.down_proj.weight").to(torch.bfloat16), "bf16")

    put_tensor("tts/final_norm", read_base("tts.model.norm.weight").to(torch.bfloat16), "bf16")

    # Fold head_code weight_norm and zero-pad rows to padded_audio (multiple of 64)
    head_folded = _fold_weight_norm(
        read_base("tts.head_code.0.parametrizations.weight.original0"),
        read_base("tts.head_code.0.parametrizations.weight.original1"),
    )
    if padded_audio > n_audio:
        pad_tail = torch.zeros((padded_audio - n_audio, h), dtype=head_folded.dtype)
        head_folded = torch.cat([head_folded, pad_tail], dim=0)
    put_tensor("tts/head_code", head_folded.to(torch.bfloat16), "bf16")

    # 2. Flow (CausalMaskedDiffWithXvec, FP32)
    t2w_dir = base.root / "assets" / "token2wav_causal_vocoder"
    flow_path = t2w_dir / "flow.pt"
    hift_path = t2w_dir / "hift_original.pt"
    if not flow_path.is_file() or not hift_path.is_file():
        raise FileNotFoundError(
            f"Missing token2wav checkpoints under {t2w_dir} (need flow.pt and hift_original.pt)"
        )
    flow_sd = torch.load(flow_path, map_location="cpu", weights_only=True)

    def put_flow(dst: str, src: str) -> None:
        put_tensor("tts/flow/" + dst, flow_sd[src].float(), "fp32")

    put_flow("input_embedding", "input_embedding.weight")
    put_flow("spk_affine_weight", "spk_embed_affine_layer.weight")
    put_flow("spk_affine_bias", "spk_embed_affine_layer.bias")
    put_flow("embed_linear_weight", "encoder.embed.out.0.weight")
    put_flow("embed_linear_bias", "encoder.embed.out.0.bias")
    put_flow("embed_norm_weight", "encoder.embed.out.1.weight")
    put_flow("embed_norm_bias", "encoder.embed.out.1.bias")
    put_flow("lookahead_conv1_weight", "encoder.pre_lookahead_layer.conv1.weight")
    put_flow("lookahead_conv1_bias", "encoder.pre_lookahead_layer.conv1.bias")
    put_flow("lookahead_conv2_weight", "encoder.pre_lookahead_layer.conv2.weight")
    put_flow("lookahead_conv2_bias", "encoder.pre_lookahead_layer.conv2.bias")

    for enc_name, count in (
        ("encoders", int(cfg["flow_encoder_layers"])),
        ("up_encoders", int(cfg["flow_up_encoder_layers"])),
    ):
        for i in range(count):
            sp = f"encoder.{enc_name}.{i}."
            dp = f"{enc_name}/{i}/"
            put_flow(dp + "norm_mha_weight", sp + "norm_mha.weight")
            put_flow(dp + "norm_mha_bias", sp + "norm_mha.bias")
            put_flow(dp + "norm_ff_weight", sp + "norm_ff.weight")
            put_flow(dp + "norm_ff_bias", sp + "norm_ff.bias")
            qkv_w = torch.cat(
                [
                    flow_sd[sp + "self_attn.linear_q.weight"],
                    flow_sd[sp + "self_attn.linear_k.weight"],
                    flow_sd[sp + "self_attn.linear_v.weight"],
                ],
                dim=0,
            ).float()
            qkv_b = torch.cat(
                [
                    flow_sd[sp + "self_attn.linear_q.bias"],
                    flow_sd[sp + "self_attn.linear_k.bias"],
                    flow_sd[sp + "self_attn.linear_v.bias"],
                ],
                dim=0,
            ).float()
            put_tensor("tts/flow/" + dp + "qkv_weight", qkv_w, "fp32")
            put_tensor("tts/flow/" + dp + "qkv_bias", qkv_b, "fp32")
            put_flow(dp + "pos_weight", sp + "self_attn.linear_pos.weight")
            put_flow(dp + "pos_bias_u", sp + "self_attn.pos_bias_u")
            put_flow(dp + "pos_bias_v", sp + "self_attn.pos_bias_v")
            put_flow(dp + "out_weight", sp + "self_attn.linear_out.weight")
            put_flow(dp + "out_bias", sp + "self_attn.linear_out.bias")
            put_flow(dp + "ff_w1_weight", sp + "feed_forward.w_1.weight")
            put_flow(dp + "ff_w1_bias", sp + "feed_forward.w_1.bias")
            put_flow(dp + "ff_w2_weight", sp + "feed_forward.w_2.weight")
            put_flow(dp + "ff_w2_bias", sp + "feed_forward.w_2.bias")

    put_flow("up_conv_weight", "encoder.up_layer.conv.weight")
    put_flow("up_conv_bias", "encoder.up_layer.conv.bias")
    put_flow("up_embed_linear_weight", "encoder.up_embed.out.0.weight")
    put_flow("up_embed_linear_bias", "encoder.up_embed.out.0.bias")
    put_flow("up_embed_norm_weight", "encoder.up_embed.out.1.weight")
    put_flow("up_embed_norm_bias", "encoder.up_embed.out.1.bias")
    put_flow("after_norm_weight", "encoder.after_norm.weight")
    put_flow("after_norm_bias", "encoder.after_norm.bias")
    put_flow("encoder_proj_weight", "encoder_proj.weight")
    put_flow("encoder_proj_bias", "encoder_proj.bias")

    # DiT estimator
    ep = "decoder.estimator."
    put_flow("dit/t_mlp0_weight", ep + "t_embedder.mlp.0.weight")
    put_flow("dit/t_mlp0_bias", ep + "t_embedder.mlp.0.bias")
    put_flow("dit/t_mlp2_weight", ep + "t_embedder.mlp.2.weight")
    put_flow("dit/t_mlp2_bias", ep + "t_embedder.mlp.2.bias")
    put_flow("dit/in_proj_weight", ep + "in_proj.weight")
    put_flow("dit/in_proj_bias", ep + "in_proj.bias")

    for i in range(int(cfg["flow_dit_depth"])):
        sp = f"{ep}blocks.{i}."
        dp = f"dit/blocks/{i}/"
        put_flow(dp + "adaln_weight", sp + "adaLN_modulation.1.weight")
        put_flow(dp + "adaln_bias", sp + "adaLN_modulation.1.bias")
        qkv_w = torch.cat(
            [
                flow_sd[sp + "attn.to_q.weight"],
                flow_sd[sp + "attn.to_k.weight"],
                flow_sd[sp + "attn.to_v.weight"],
            ],
            dim=0,
        ).float()
        qkv_b = torch.cat(
            [
                flow_sd[sp + "attn.to_q.bias"],
                flow_sd[sp + "attn.to_k.bias"],
                flow_sd[sp + "attn.to_v.bias"],
            ],
            dim=0,
        ).float()
        put_tensor("tts/flow/" + dp + "qkv_weight", qkv_w, "fp32")
        put_tensor("tts/flow/" + dp + "qkv_bias", qkv_b, "fp32")
        put_flow(dp + "q_norm_weight", sp + "attn.q_norm.weight")
        put_flow(dp + "q_norm_bias", sp + "attn.q_norm.bias")
        put_flow(dp + "k_norm_weight", sp + "attn.k_norm.weight")
        put_flow(dp + "k_norm_bias", sp + "attn.k_norm.bias")
        put_flow(dp + "proj_weight", sp + "attn.proj.weight")
        put_flow(dp + "proj_bias", sp + "attn.proj.bias")
        put_flow(dp + "conv1_weight", sp + "conv.block.1.weight")
        put_flow(dp + "conv1_bias", sp + "conv.block.1.bias")
        put_flow(dp + "conv_norm_weight", sp + "conv.block.3.weight")
        put_flow(dp + "conv_norm_bias", sp + "conv.block.3.bias")
        put_flow(dp + "conv2_weight", sp + "conv.block.6.weight")
        put_flow(dp + "conv2_bias", sp + "conv.block.6.bias")
        put_flow(dp + "mlp_fc1_weight", sp + "mlp.fc1.weight")
        put_flow(dp + "mlp_fc1_bias", sp + "mlp.fc1.bias")
        put_flow(dp + "mlp_fc2_weight", sp + "mlp.fc2.weight")
        put_flow(dp + "mlp_fc2_bias", sp + "mlp.fc2.bias")

    put_flow("dit/final_adaln_weight", ep + "final_layer.adaLN_modulation.1.weight")
    put_flow("dit/final_adaln_bias", ep + "final_layer.adaLN_modulation.1.bias")
    put_flow("dit/final_linear_weight", ep + "final_layer.linear.weight")
    put_flow("dit/final_linear_bias", ep + "final_layer.linear.bias")

    # 3. HiFT (HiFTGenerator, FP32 with weight_norm folded offline)
    raw_hift = torch.load(hift_path, map_location="cpu", weights_only=True)
    hift_sd = {k.removeprefix("generator."): v for k, v in raw_hift.items()}

    def put_hift_wn(dst: str, src_prefix: str) -> None:
        w = _fold_weight_norm(
            hift_sd[src_prefix + ".parametrizations.weight.original0"],
            hift_sd[src_prefix + ".parametrizations.weight.original1"],
        )
        put_tensor("tts/hift/" + dst + "_weight", w.float(), "fp32")
        put_tensor("tts/hift/" + dst + "_bias", hift_sd[src_prefix + ".bias"].float(), "fp32")

    for i in range(5):
        put_hift_wn(f"f0/conv{i}", f"f0_predictor.condnet.{2 * i}")
    put_tensor("tts/hift/f0/classifier_weight", hift_sd["f0_predictor.classifier.weight"].float(), "fp32")
    put_tensor("tts/hift/f0/classifier_bias", hift_sd["f0_predictor.classifier.bias"].float(), "fp32")
    put_tensor("tts/hift/source_linear_weight", hift_sd["m_source.l_linear.weight"].float(), "fp32")
    put_tensor("tts/hift/source_linear_bias", hift_sd["m_source.l_linear.bias"].float(), "fp32")

    put_hift_wn("conv_pre", "conv_pre")
    for i in range(3):
        put_hift_wn(f"ups/{i}/conv", f"ups.{i}")
        put_tensor(f"tts/hift/source_downs/{i}/weight", hift_sd[f"source_downs.{i}.weight"].float(), "fp32")
        put_tensor(f"tts/hift/source_downs/{i}/bias", hift_sd[f"source_downs.{i}.bias"].float(), "fp32")
        for d in range(3):
            put_hift_wn(f"source_resblocks/{i}/{d}/conv1", f"source_resblocks.{i}.convs1.{d}")
            put_hift_wn(f"source_resblocks/{i}/{d}/conv2", f"source_resblocks.{i}.convs2.{d}")
            put_tensor(
                f"tts/hift/source_resblocks/{i}/{d}/act1_alpha",
                hift_sd[f"source_resblocks.{i}.activations1.{d}.alpha"].float(),
                "fp32",
            )
            put_tensor(
                f"tts/hift/source_resblocks/{i}/{d}/act2_alpha",
                hift_sd[f"source_resblocks.{i}.activations2.{d}.alpha"].float(),
                "fp32",
            )

    for r in range(9):
        for d in range(3):
            put_hift_wn(f"resblocks/{r}/{d}/conv1", f"resblocks.{r}.convs1.{d}")
            put_hift_wn(f"resblocks/{r}/{d}/conv2", f"resblocks.{r}.convs2.{d}")
            put_tensor(
                f"tts/hift/resblocks/{r}/{d}/act1_alpha",
                hift_sd[f"resblocks.{r}.activations1.{d}.alpha"].float(),
                "fp32",
            )
            put_tensor(
                f"tts/hift/resblocks/{r}/{d}/act2_alpha",
                hift_sd[f"resblocks.{r}.activations2.{d}.alpha"].float(),
                "fp32",
            )

    put_hift_wn("conv_post", "conv_post")

    # 4. Offline voice prompt presets (zero runtime ONNXRuntime dependency)
    if not voice_paths:
        raise ValueError("tts component requires at least one reference voice WAV (assets/ref_audio_*.wav or --voice NAME=WAV)")
    for voice_name, wav_path in voice_paths.items():
        prompt_tokens, prompt_mels, spk_emb = extract_voice_prompt(wav_path, t2w_dir)
        put_tensor(f"tts/voices/{voice_name}/prompt_tokens", prompt_tokens, "int32")
        put_tensor(f"tts/voices/{voice_name}/prompt_mels", prompt_mels, "fp32")
        put_tensor(f"tts/voices/{voice_name}/spk_emb", spk_emb, "fp32")
