#include "ninfer/artifact/layouts.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/schema.h"

namespace ninfer::artifact {

WeightGeometry describe_tensor(const TensorObject& object) {
    try {
        const auto format = parse_format(object.format);
        const auto layout = parse_layout(object.layout);
        WeightLayoutParameters parameters{};
        if (layout == QuantLayout::Csf32) {
            const auto found = object.layout_parameters.find("exception_count");
            if (object.layout_parameters.size() != 1 || found == object.layout_parameters.end()) {
                throw ArtifactError("CSF requires exactly the exception_count layout parameter");
            }
            parameters.exception_count = found->second;
        } else if (!object.layout_parameters.empty()) {
            throw ArtifactError(object.layout + " does not accept layout parameters");
        }
        auto geometry = weight_geometry(format, layout, object.shape, parameters);
        if (geometry.bytes != object.bytes || (object.offset % geometry.alignment) != 0) {
            throw ArtifactError("encoded size or object alignment differs from layout");
        }
        return geometry;
    } catch (const std::exception& error) {
        throw ArtifactError(object.id + ": " + error.what());
    }
}

} // namespace ninfer::artifact
