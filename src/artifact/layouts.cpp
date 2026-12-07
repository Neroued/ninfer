#include "ninfer/artifact/layouts.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/schema.h"

namespace ninfer::artifact {

WeightGeometry describe_tensor(const TensorObject& object) {
    try {
        auto geometry = weight_geometry(parse_format(object.format), parse_layout(object.layout),
                                        object.shape, {object.exception_count});
        if (geometry.bytes != object.bytes || (object.offset % geometry.alignment) != 0) {
            throw ArtifactError("encoded size or object alignment differs from layout");
        }
        return geometry;
    } catch (const std::exception& error) {
        throw ArtifactError(object.id + ": " + error.what());
    }
}

} // namespace ninfer::artifact
