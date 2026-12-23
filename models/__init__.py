from models.utils import (
    get_parameters,
    set_parameters,
    count_parameters,
    get_bn_mask,
    get_buffer_mask,
    get_var_buffer_mask,
    set_parameters_fedbn,
    is_bn_key,
)
from models.baseline import BaselineCNN, ClassicCNN, PaperCNN
from models.baseline_bn import BaselineBN, BaselineCNN_BN, ClassicBN, PaperBN
from models.factory import get_model, set_seed
from models.multi_bn import (
    DEFAULT_ROUTING_MODE,
    MULTI_BN_WRAPPER_TYPE,
    ROUTING_MODES,
    MultiBNWrapper,
    build_multi_bn_checkpoint,
    extract_bn_state_dict,
    get_bn_keys,
    is_multi_bn_checkpoint,
)

try:
    from models.mobilenet_v3 import (
        MobileNetV3Small,
        build_mobilenet_v3_small,
    )
    _HAS_MOBILENET_V3 = True
except ImportError:
    _HAS_MOBILENET_V3 = False

__all__ = [
    "BaselineCNN",
    "ClassicCNN",
    "PaperCNN",
    "BaselineBN",
    "BaselineCNN_BN",
    "ClassicBN",
    "PaperBN",
    "get_model",
    "set_seed",
    "get_parameters",
    "set_parameters",
    "count_parameters",
    "get_bn_mask",
    "get_buffer_mask",
    "get_var_buffer_mask",
    "set_parameters_fedbn",
    "is_bn_key",
    "MULTI_BN_WRAPPER_TYPE",
    "ROUTING_MODES",
    "DEFAULT_ROUTING_MODE",
    "get_bn_keys",
    "extract_bn_state_dict",
    "is_multi_bn_checkpoint",
    "build_multi_bn_checkpoint",
    "MultiBNWrapper",
]

if _HAS_MOBILENET_V3:
    __all__.extend(
        [
            "build_mobilenet_v3_small",
            "MobileNetV3Small",
        ]
    )
