#include "ninfer/media/audio.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/opt.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
}

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::media::audio {
namespace {

using decode::Error;
using decode::ErrorKind;

constexpr double kPi = 3.14159265358979323846;

std::string av_error_str(int code) {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> buf{};
    av_strerror(code, buf.data(), buf.size());
    return buf.data();
}

[[noreturn]] void throw_invalid_audio(std::string message) {
    throw Error(ErrorKind::InvalidInput, std::move(message));
}

struct BufferCursor {
    const std::uint8_t* data = nullptr;
    std::size_t size         = 0;
    std::size_t offset       = 0;
};

int read_packet(void* opaque, std::uint8_t* output, int size) {
    auto& cursor = *static_cast<BufferCursor*>(opaque);
    if (cursor.offset == cursor.size) { return AVERROR_EOF; }
    const std::size_t amount =
        std::min<std::size_t>(static_cast<std::size_t>(size), cursor.size - cursor.offset);
    std::memcpy(output, cursor.data + cursor.offset, amount);
    cursor.offset += amount;
    return static_cast<int>(amount);
}

std::int64_t seek_packet(void* opaque, std::int64_t offset, int whence) {
    auto& cursor = *static_cast<BufferCursor*>(opaque);
    if (whence == AVSEEK_SIZE) { return static_cast<std::int64_t>(cursor.size); }
    const int base_kind = whence & ~AVSEEK_FORCE;
    std::int64_t base   = 0;
    if (base_kind == SEEK_CUR) {
        base = static_cast<std::int64_t>(cursor.offset);
    } else if (base_kind == SEEK_END) {
        base = static_cast<std::int64_t>(cursor.size);
    } else if (base_kind != SEEK_SET) {
        return AVERROR(EINVAL);
    }
    if (offset < -base || base + offset < 0 ||
        static_cast<std::uint64_t>(base + offset) > cursor.size) {
        return AVERROR(EINVAL);
    }
    cursor.offset = static_cast<std::size_t>(base + offset);
    return static_cast<std::int64_t>(cursor.offset);
}

class AudioDecoder {
public:
    AudioDecoder(std::span<const std::uint8_t> bytes, const decode::Policy& policy,
                 std::uint32_t target_sr, bool allow_missing_stream)
        : policy_(policy), target_sr_(target_sr) {
        if (policy.max_bytes == 0U) {
            throw std::invalid_argument("media byte limit must be positive");
        }
        if (bytes.empty()) { throw_invalid_audio("audio bytes are empty"); }
        if (bytes.size() > policy.max_bytes) {
            throw Error(ErrorKind::BudgetExceeded, "audio bytes exceed byte limit");
        }
        if (target_sr == 0U) {
            throw std::invalid_argument("target sample rate must be positive");
        }

        try {
            format_ = avformat_alloc_context();
            if (!format_) { throw std::bad_alloc(); }
            cursor_ = BufferCursor{bytes.data(), bytes.size(), 0U};
            auto* buffer = static_cast<std::uint8_t*>(av_malloc(32'768));
            if (!buffer) { throw std::bad_alloc(); }
            io_ = avio_alloc_context(buffer, 32'768, 0, &cursor_, read_packet, nullptr, seek_packet);
            if (!io_) {
                av_free(buffer);
                throw std::bad_alloc();
            }
            format_->pb = io_;
            format_->flags |= AVFMT_FLAG_CUSTOM_IO;
            AVFormatContext* raw = format_;
            int rc               = avformat_open_input(&raw, nullptr, nullptr, nullptr);
            format_              = raw;
            if (rc < 0) { throw_invalid_audio("failed to open audio media: " + av_error_str(rc)); }
            if ((rc = avformat_find_stream_info(format_, nullptr)) < 0) {
                throw_invalid_audio("failed to inspect audio media: " + av_error_str(rc));
            }
            stream_index_ = av_find_best_stream(format_, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
            if (stream_index_ < 0) {
                if (allow_missing_stream) { return; }
                throw_invalid_audio("media does not contain an audio stream");
            }
            const AVStream* stream = format_->streams[stream_index_];
            const AVCodec* decoder = avcodec_find_decoder(stream->codecpar->codec_id);
            if (!decoder) { throw_invalid_audio("unsupported audio codec"); }
            codec_ = avcodec_alloc_context3(decoder);
            if (!codec_) { throw std::bad_alloc(); }
            if ((rc = avcodec_parameters_to_context(codec_, stream->codecpar)) < 0) {
                throw_invalid_audio("failed to configure audio decoder: " + av_error_str(rc));
            }
            if ((rc = avcodec_open2(codec_, decoder, nullptr)) < 0) {
                throw_invalid_audio("failed to open audio decoder: " + av_error_str(rc));
            }
            packet_ = av_packet_alloc();
            frame_  = av_frame_alloc();
            if (!packet_ || !frame_) { throw std::bad_alloc(); }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~AudioDecoder() { cleanup(); }

    AudioDecoder(const AudioDecoder&)            = delete;
    AudioDecoder& operator=(const AudioDecoder&) = delete;

    [[nodiscard]] bool has_audio_stream() const noexcept { return stream_index_ >= 0; }

    DecodedAudio decode_all() {
        DecodedAudio out{};
        out.sample_rate = target_sr_;
        if (!has_audio_stream()) { return out; }

        const std::uint64_t max_samples =
            policy_.max_audio_duration_seconds > 0.0
                ? static_cast<std::uint64_t>(
                      std::ceil(policy_.max_audio_duration_seconds * static_cast<double>(target_sr_)))
                : std::numeric_limits<std::uint64_t>::max();

        auto ensure_swr = [&](const AVFrame* f) {
            if (swr_) { return; }
            AVChannelLayout out_layout = AV_CHANNEL_LAYOUT_MONO;
            AVChannelLayout in_layout{};
            if (f->ch_layout.nb_channels > 0) {
                if (av_channel_layout_copy(&in_layout, &f->ch_layout) < 0) {
                    throw_invalid_audio("failed to copy input audio channel layout");
                }
            } else {
                av_channel_layout_default(&in_layout, std::max(1, codec_->ch_layout.nb_channels));
            }
            const int in_sr = f->sample_rate > 0 ? f->sample_rate : codec_->sample_rate;
            if (in_sr <= 0) {
                av_channel_layout_uninit(&in_layout);
                throw_invalid_audio("invalid input audio sample rate");
            }
            const auto in_fmt = static_cast<AVSampleFormat>(f->format);
            SwrContext* raw_swr = nullptr;
            const int rc        = swr_alloc_set_opts2(
                &raw_swr, &out_layout, AV_SAMPLE_FMT_FLT, static_cast<int>(target_sr_), &in_layout,
                in_fmt, in_sr, 0, nullptr);
            av_channel_layout_uninit(&in_layout);
            if (rc < 0 || !raw_swr) {
                throw_invalid_audio("failed to allocate audio resampler: " + av_error_str(rc));
            }
            swr_ = raw_swr;
            if (const int irc = swr_init(swr_); irc < 0) {
                throw_invalid_audio("failed to initialize audio resampler: " + av_error_str(irc));
            }
        };

        auto append_resampled = [&](const std::uint8_t* const* in_data, int in_nb_samples) {
            const int out_cap = swr_get_out_samples(swr_, in_nb_samples);
            if (out_cap <= 0) { return; }
            if (out.samples.size() + static_cast<std::size_t>(out_cap) > max_samples + target_sr_) {
                throw Error(ErrorKind::BudgetExceeded, "decoded audio exceeds duration budget");
            }
            const std::size_t old_size = out.samples.size();
            out.samples.resize(old_size + static_cast<std::size_t>(out_cap));
            auto* dst_ptr = reinterpret_cast<std::uint8_t*>(out.samples.data() + old_size);
            const int got = swr_convert(swr_, &dst_ptr, out_cap, in_data, in_nb_samples);
            if (got < 0) {
                throw_invalid_audio("audio resampling failed: " + av_error_str(got));
            }
            out.samples.resize(old_size + static_cast<std::size_t>(got));
            if (out.samples.size() > max_samples) {
                throw Error(ErrorKind::BudgetExceeded, "decoded audio exceeds duration budget");
            }
        };

        auto drain_frames = [&] {
            while (true) {
                const int rc = avcodec_receive_frame(codec_, frame_);
                if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) { break; }
                if (rc < 0) {
                    throw_invalid_audio("audio frame decode failed: " + av_error_str(rc));
                }
                if (policy_.checkpoint) { policy_.checkpoint(); }
                ensure_swr(frame_);
                append_resampled(const_cast<const std::uint8_t* const*>(frame_->extended_data),
                                 frame_->nb_samples);
                av_frame_unref(frame_);
            }
        };

        while (true) {
            const int rc = av_read_frame(format_, packet_);
            if (rc == AVERROR_EOF) { break; }
            if (rc < 0) {
                throw_invalid_audio("failed to read audio packet: " + av_error_str(rc));
            }
            if (packet_->stream_index == stream_index_) {
                const int send_rc = avcodec_send_packet(codec_, packet_);
                if (send_rc < 0 && send_rc != AVERROR(EAGAIN)) {
                    av_packet_unref(packet_);
                    throw_invalid_audio("audio packet decode error: " + av_error_str(send_rc));
                }
                drain_frames();
            }
            av_packet_unref(packet_);
        }

        // Flush codec and resampler tail.
        (void)avcodec_send_packet(codec_, nullptr);
        drain_frames();
        if (swr_) { append_resampled(nullptr, 0); }

        return out;
    }

private:
    void cleanup() noexcept {
        if (swr_) { swr_free(&swr_); }
        if (frame_) { av_frame_free(&frame_); }
        if (packet_) { av_packet_free(&packet_); }
        if (codec_) { avcodec_free_context(&codec_); }
        if (format_) { avformat_close_input(&format_); }
        if (io_) {
            av_freep(&io_->buffer);
            avio_context_free(&io_);
        }
    }

    const decode::Policy& policy_;
    std::uint32_t target_sr_ = kWhisperSampleRate;
    BufferCursor cursor_{};
    AVIOContext* io_         = nullptr;
    AVFormatContext* format_ = nullptr;
    AVCodecContext* codec_   = nullptr;
    SwrContext* swr_         = nullptr;
    AVPacket* packet_        = nullptr;
    AVFrame* frame_          = nullptr;
    int stream_index_        = -1;
};

// Precomputed constants for Whisper 80-bin Log-Mel spectrogram (n_fft=400, hop=160, sr=16000).
struct WhisperTables {
    static constexpr int kNfft     = kWhisperFftSize;     // 400
    static constexpr int kBins     = kNfft / 2 + 1;       // 201
    static constexpr int kNumMels  = kWhisperNumMels;     // 80

    std::array<float, kNfft> hann{};
    // Row-major [kBins, kNfft] cos & sin DFT basis multiplied by hann[n] for single-pass MAC.
    std::vector<float> cos_basis;
    std::vector<float> sin_basis;
    // Sparse Slaney mel filterbank: per mel bin m, store [begin_k, end_k) and weights.
    struct MelBin {
        int begin = 0;
        int end   = 0;
        std::vector<float> weights;
    };
    std::array<MelBin, kNumMels> mel_bins{};

    WhisperTables() {
        for (int n = 0; n < kNfft; ++n) {
            hann[static_cast<std::size_t>(n)] = static_cast<float>(
                0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) /
                                      static_cast<double>(kNfft))));
        }

        cos_basis.resize(static_cast<std::size_t>(kBins) * static_cast<std::size_t>(kNfft));
        sin_basis.resize(static_cast<std::size_t>(kBins) * static_cast<std::size_t>(kNfft));
        for (int k = 0; k < kBins; ++k) {
            const double freq = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(kNfft);
            float* c_row = cos_basis.data() + static_cast<std::size_t>(k) * kNfft;
            float* s_row = sin_basis.data() + static_cast<std::size_t>(k) * kNfft;
            for (int n = 0; n < kNfft; ++n) {
                const double angle = freq * static_cast<double>(n);
                c_row[n]           = static_cast<float>(std::cos(angle));
                s_row[n]           = static_cast<float>(std::sin(angle));
            }
        }

        // Exact Slaney mel filterbank matching transformers.audio_utils.mel_filter_bank(...,
        // num_frequency_bins=201, num_mel_filters=80, min_frequency=0.0, max_frequency=8000.0,
        // sampling_rate=16000, norm="slaney", mel_scale="slaney").
        constexpr double f_sp        = 200.0 / 3.0;
        constexpr double min_log_hz  = 1000.0;
        constexpr double min_log_mel = min_log_hz / f_sp;
        const double logstep         = std::log(6.4) / 27.0;

        auto hz_to_mel = [&](double f) {
            return f >= min_log_hz ? (min_log_mel + std::log(f / min_log_hz) / logstep)
                                   : (f / f_sp);
        };
        auto mel_to_hz = [&](double m) {
            return m >= min_log_mel ? (min_log_hz * std::exp(logstep * (m - min_log_mel)))
                                    : (f_sp * m);
        };

        const double mel_min = hz_to_mel(0.0);
        const double mel_max = hz_to_mel(static_cast<double>(kWhisperSampleRate) * 0.5);

        std::array<double, kNumMels + 2> filter_freqs{};
        for (int i = 0; i < kNumMels + 2; ++i) {
            const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) /
                                             static_cast<double>(kNumMels + 1);
            filter_freqs[static_cast<std::size_t>(i)] = mel_to_hz(mel);
        }

        std::array<double, kBins> fft_freqs{};
        for (int k = 0; k < kBins; ++k) {
            fft_freqs[static_cast<std::size_t>(k)] =
                static_cast<double>(k) * (static_cast<double>(kWhisperSampleRate) * 0.5) /
                static_cast<double>(kBins - 1);
        }

        for (int m = 0; m < kNumMels; ++m) {
            const double f_left   = filter_freqs[static_cast<std::size_t>(m)];
            const double f_center = filter_freqs[static_cast<std::size_t>(m + 1)];
            const double f_right  = filter_freqs[static_cast<std::size_t>(m + 2)];
            const double enorm    = 2.0 / (f_right - f_left);
            int first             = kBins;
            int last              = 0;
            std::array<float, kBins> row{};
            for (int k = 0; k < kBins; ++k) {
                const double fk    = fft_freqs[static_cast<std::size_t>(k)];
                const double lower = (fk - f_left) / (f_center - f_left);
                const double upper = (f_right - fk) / (f_right - f_center);
                const double w     = std::max(0.0, std::min(lower, upper)) * enorm;
                row[static_cast<std::size_t>(k)] = static_cast<float>(w);
                if (w > 0.0) {
                    first = std::min(first, k);
                    last  = std::max(last, k + 1);
                }
            }
            auto& bin = mel_bins[static_cast<std::size_t>(m)];
            if (first < last) {
                bin.begin = first;
                bin.end   = last;
                bin.weights.assign(row.begin() + first, row.begin() + last);
            }
        }
    }
};

const WhisperTables& whisper_tables() {
    static const WhisperTables kTables{};
    return kTables;
}

} // namespace

DecodedAudio decode_audio_pcm(std::span<const std::uint8_t> bytes, const decode::Policy& policy,
                              std::uint32_t target_sample_rate) {
    AudioDecoder decoder(bytes, policy, target_sample_rate, /*allow_missing_stream=*/false);
    return decoder.decode_all();
}

std::optional<DecodedAudio> try_decode_audio_track(std::span<const std::uint8_t> bytes,
                                                   const decode::Policy& policy,
                                                   std::uint32_t target_sample_rate) {
    AudioDecoder decoder(bytes, policy, target_sample_rate, /*allow_missing_stream=*/true);
    if (!decoder.has_audio_stream()) { return std::nullopt; }
    auto audio = decoder.decode_all();
    if (audio.samples.empty()) { return std::nullopt; }
    return audio;
}

WhisperLogMel compute_whisper_log_mel_80(std::span<const float> pcm_16k) {
    WhisperLogMel out{};
    if (pcm_16k.empty()) { return out; }

    // Clamp single-segment length to 30s (caller chunks longer audio at 30s boundaries).
    const std::size_t n_samples = std::min(pcm_16k.size(), kWhisperChunkMaxSamples);
    const std::int32_t n_frames = whisper_mel_frames(n_samples);
    out.num_mels                = kWhisperNumMels;
    out.frames                  = n_frames;
    out.data.resize(static_cast<std::size_t>(kWhisperNumMels) * static_cast<std::size_t>(n_frames));

    const auto& tbl = whisper_tables();
    constexpr int kNfft    = WhisperTables::kNfft;
    constexpr int kHalfFft = kNfft / 2;
    constexpr int kBins    = WhisperTables::kBins;
    constexpr int kMaxLen  = static_cast<int>(kWhisperChunkMaxSamples);

    std::array<float, kNfft> frame{};
    std::array<float, kBins> power{};
    float max_log_spec = -std::numeric_limits<float>::infinity();

    for (std::int32_t t = 0; t < n_frames; ++t) {
        const int base = static_cast<int>(t) * kWhisperHopLength - kHalfFft;
        for (int n = 0; n < kNfft; ++n) {
            int idx = base + n;
            if (idx < 0) {
                idx = -idx; // Reflect padding at left boundary of 30s zero-padded waveform
            } else if (idx >= kMaxLen) {
                idx = 2 * (kMaxLen - 1) - idx; // Reflect padding at right boundary of 30s waveform
            }
            const float sample = (idx >= 0 && static_cast<std::size_t>(idx) < n_samples)
                                     ? pcm_16k[static_cast<std::size_t>(idx)]
                                     : 0.0F;
            frame[static_cast<std::size_t>(n)] = sample * tbl.hann[static_cast<std::size_t>(n)];
        }

        // Compute power spectrum |STFT(t, k)|^2 for k = 0 .. 200.
        for (int k = 0; k < kBins; ++k) {
            const float* c_row = tbl.cos_basis.data() + static_cast<std::size_t>(k) * kNfft;
            const float* s_row = tbl.sin_basis.data() + static_cast<std::size_t>(k) * kNfft;
            float re           = 0.0F;
            float im           = 0.0F;
            for (int n = 0; n < kNfft; ++n) {
                const float x = frame[static_cast<std::size_t>(n)];
                re += x * c_row[n];
                im += x * s_row[n];
            }
            power[static_cast<std::size_t>(k)] = re * re + im * im;
        }

        // Apply sparse Slaney 80-bin Mel filterbank + log10(max(val, 1e-10)).
        float* dst_col =
            out.data.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(kWhisperNumMels);
        for (int m = 0; m < kWhisperNumMels; ++m) {
            const auto& bin = tbl.mel_bins[static_cast<std::size_t>(m)];
            float sum       = 0.0F;
            for (int k = bin.begin; k < bin.end; ++k) {
                sum += power[static_cast<std::size_t>(k)] *
                       bin.weights[static_cast<std::size_t>(k - bin.begin)];
            }
            const float log_val = std::log10(std::max(sum, 1.0e-10F));
            dst_col[m]          = log_val;
            max_log_spec        = std::max(max_log_spec, log_val);
        }
    }

    const float floor_val = max_log_spec - 8.0F;
    for (float& v : out.data) {
        v = (std::max(v, floor_val) + 4.0F) * 0.25F;
    }
    return out;
}

} // namespace ninfer::media::audio
