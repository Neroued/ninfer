#include "models/qwen4/ple/disk/table.h"

#include <algorithm>

namespace ninfer::models::qwen4::ple::disk {

struct Table::Impl {
    LookupParameters parameters;
    artifact::FileBacking backing;
    std::vector<artifact::FileObjectView> objects;
    std::vector<Nf4Bf16Lut> luts;
    std::size_t max_segments = 0;

    Impl(const artifact::Reader& reader, LookupParameters params) : parameters(std::move(params)) {
        std::vector<artifact::ObjectHandle> handles;
        handles.reserve(parameters.shards.size());
        for (const auto& shard : parameters.shards) handles.push_back(shard.object);
        backing = artifact::prepare_file_backing(reader, handles);
        objects.reserve(handles.size());
        const bool nf4 = parameters.row.format == QType::NF4_G16_E4M3FN;
        if (nf4) luts.reserve(handles.size());
        for (const auto& shard : parameters.shards) {
            const auto view = backing.object(shard.object);
            max_segments    = std::max(max_segments, view.segments.size());
            objects.push_back(view);
            if (nf4) {
                try {
                    luts.push_back(make_nf4_bf16_lut(shard.divisor));
                } catch (const std::invalid_argument& e) {
                    throw artifact::ArtifactError(reader.directory().tensor(shard.object).id +
                                                  ": " + e.what());
                }
            }
        }
    }
};

Table::Table(const artifact::Reader& reader, LookupParameters parameters)
    : impl_(std::make_unique<Impl>(reader, std::move(parameters))) {}

Table::~Table()                           = default;
Table::Table(Table&&) noexcept            = default;
Table& Table::operator=(Table&&) noexcept = default;

RowSource Table::row(std::uint32_t global_row) const {
    const auto& parameters = impl_->parameters;
    const auto index       = parameters.shard_index(global_row);
    const auto& shard      = parameters.shards[index];
    const auto local       = global_row - (shard.row_end - shard.geometry.shape[0]);
    return {impl_->objects[index], parameters.row_byte_offset(shard, local),
            impl_->luts.empty() ? nullptr : &impl_->luts[index]};
}

const LookupParameters& Table::parameters() const noexcept { return impl_->parameters; }

std::span<const io::FileView> Table::files() const noexcept { return impl_->backing.files(); }

TableGeometry Table::geometry() const noexcept {
    TableGeometry out{parameters().row, impl_->max_segments};
    for (const auto file : files()) {
        out.memory_alignment = std::max(out.memory_alignment, std::size_t(file.memory_alignment));
        out.read_alignment   = std::max({out.read_alignment, std::size_t(file.offset_alignment),
                                         std::size_t(file.memory_alignment)});
    }
    return out;
}

} // namespace ninfer::models::qwen4::ple::disk
