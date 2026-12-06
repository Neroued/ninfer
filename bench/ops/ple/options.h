#pragma once

#include "op_measurement.cuh"
#include "ragged_workload.h"

#include <limits>
#include <optional>

namespace ninfer::bench::ple {

struct Options {
    measurement::Options timing;
    std::string op = "conv-add-norm", valid = "dense", accepted = "dense";
    std::string lookup_shards = "lower";
    std::vector<int> tokens{1};
    std::vector<ragged::SegmentSpec> ragged_specs;
    ragged::StateOffsetForm state_form = ragged::StateOffsetForm::Distinct;
    int batch = 1, offset = 0, features = 2560;
    bool separate = false;
    bool inplace  = false;
};

inline Options parse_options(int argc, char** argv) {
    Options o;
    bool explicit_tokens = false, lookup_option = false, explicit_state = false;
    std::optional<std::string_view> ragged_text;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::cout
                << "PLE lookup, gate, convolution and state extraction benchmark\n"
                   "  --op "
                   "lookup|gate|conv-add|conv-add-norm|state-extract|gate-conv-norm-record|gate-"
                   "conv-norm-update\n"
                   "  --features 2048|2560 (dense PLE), --separate (time the composed gate-conv "
                   "entries)\n"
                   "  --lookup-shards lower|upper|alternating|all|none (lookup only)\n"
                   "  --tokens T[,T...] or --sweep START:END[:STEP] --batch B\n"
                   "  --valid dense|mixed|N[,N...] --offset N (gate/convolution)\n"
                   "  --accepted dense|mixed|N[,N...] (state extraction) --inplace\n"
                   "  --ragged-segments SPEC (lookup, convolution and extraction)\n"
                   "  --state-form distinct|alias|mixed|permuted|shared-source (ragged)\n"
                   "  alias and mixed state forms require state-extract.\n"
                   "Default H=2560, streams=4, history=9, B>=1. Defaults: conv-add-norm, T=B=1.\n";
            measurement::help();
            std::exit(0);
        }
        if (flag == "--separate") {
            o.separate = true;
            continue;
        }
        if (flag == "--inplace") {
            o.inplace = true;
            continue;
        }
        const auto value = measurement::take(argc, argv, i);
        if (flag == "--op")
            o.op = value;
        else if (flag == "--features")
            o.features = measurement::integer(value);
        else if (flag == "--tokens" || flag == "--sweep") {
            if (explicit_tokens) throw std::invalid_argument("specify one token extent or sweep");
            explicit_tokens = true;
            o.tokens =
                flag == "--tokens" ? measurement::integers(value) : measurement::sweep(value);
        } else if (flag == "--ragged-segments")
            ragged_text = value;
        else if (flag == "--state-form") {
            o.state_form   = ragged::parse_state_form(value);
            explicit_state = true;
        } else if (flag == "--batch")
            o.batch = measurement::integer(value);
        else if (flag == "--offset")
            o.offset = measurement::integer(value, 0);
        else if (flag == "--valid")
            o.valid = value;
        else if (flag == "--accepted")
            o.accepted = value;
        else if (flag == "--lookup-shards") {
            o.lookup_shards = value;
            lookup_option   = true;
        } else if (!measurement::parse(o.timing, flag, value))
            throw std::invalid_argument("unknown option: " + std::string(flag));
    }
    const bool combined = o.op == "gate-conv-norm-record" || o.op == "gate-conv-norm-update";
    if (o.features != 2048 && o.features != 2560) throw std::invalid_argument("invalid PLE width");
    if ((ragged_text || o.op == "lookup") && o.features != 2560)
        throw std::invalid_argument("--features applies to dense PLE");
    if (o.separate && !combined)
        throw std::invalid_argument("--separate requires a gate-conv workload");
    if (o.op == "gate-conv-norm-update" && o.offset)
        throw std::invalid_argument("state update uses record origin zero");
    if (!combined && o.op != "gate" && o.op != "conv-add" && o.op != "conv-add-norm" &&
        o.op != "state-extract" && o.op != "lookup")
        throw std::invalid_argument("unsupported Op");
    if (ragged_text) {
        if (explicit_tokens)
            throw std::invalid_argument(
                "--ragged-segments is mutually exclusive with --tokens and --sweep");
        if (combined || o.op == "gate" || o.offset || o.batch != 1 || o.valid != "dense" ||
            o.accepted != "dense")
            throw std::invalid_argument("ragged segments require lookup, convolution or "
                                        "extraction, offset 0, batch 1 and dense prefixes");
        if (o.op != "state-extract" && (o.state_form == ragged::StateOffsetForm::Alias ||
                                        o.state_form == ragged::StateOffsetForm::Mixed))
            throw std::invalid_argument(
                "read-only PLE history supports distinct, permuted and shared-source state forms");
        if (o.op == "state-extract" && o.inplace) {
            if (explicit_state && o.state_form != ragged::StateOffsetForm::Alias)
                throw std::invalid_argument("state-extract --inplace requires alias state form");
            o.state_form = ragged::StateOffsetForm::Alias;
        }
        o.ragged_specs = ragged::parse_ragged_specs(*ragged_text);
    } else if (explicit_state)
        throw std::invalid_argument("state-form requires ragged segments");
    if (o.op == "gate" && o.inplace) throw std::invalid_argument("gate has no in-place output");
    if ((lookup_option && o.op != "lookup") ||
        (o.op == "lookup" && (o.inplace || o.offset || o.accepted != "dense")))
        throw std::invalid_argument("options do not belong to lookup");
    if (o.lookup_shards != "lower" && o.lookup_shards != "upper" &&
        o.lookup_shards != "alternating" && o.lookup_shards != "all" && o.lookup_shards != "none")
        throw std::invalid_argument("invalid lookup shard placement");
    if ((o.op == "state-extract" && o.offset != 0) ||
        (o.op != "state-extract" && o.accepted != "dense"))
        throw std::invalid_argument(
            "offset applies to gate/convolution; accepted applies to extraction");
    if (*std::max_element(o.tokens.begin(), o.tokens.end()) >
        std::numeric_limits<int>::max() - o.offset)
        throw std::invalid_argument("record capacity exceeds the Tensor extent domain");
    return o;
}

inline std::vector<int> extents(const std::string& mode, int t, int b) {
    std::vector<int> result;
    if (mode == "dense")
        result.assign(b, t);
    else if (mode == "mixed") {
        for (int i = 0; i < b; ++i) result.push_back(i == 0 ? 0 : std::max(1, t - i % t));
    } else
        result = measurement::integers(mode, 0);
    if (result.size() != std::size_t(b) || *std::max_element(result.begin(), result.end()) > t)
        throw std::invalid_argument("prefix lengths must fit T/B");
    return result;
}

inline std::string csv_list(const std::vector<int>& values) {
    std::string result;
    for (int x : values) {
        if (!result.empty()) result += ':';
        result += std::to_string(x);
    }
    return result;
}

} // namespace ninfer::bench::ple
