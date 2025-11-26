# from .cifar import ResNet18, ResNeXt29
# from .dubn import (
#     WideResNetDuBIN40x2,
#     WideResNetDuBIN40x4,
#     ResNeXt29DuBIN,
#     ResNet18DuBN,
#     ResNet18DuBIN
# )
# from .wrn import WideResNet40x2, WideResNet40x4, WideResNet28x10
# from .imagenet import ResNet18DuBIN, ResNet50DuBIN
# from .compact_transformers import cct_7_3x1_32, cct_14_7x2_224, cvt_7_4_32, vit_lite_7_4_32, vit_lite_7_4_32_negative, vit_lite_7_4_32_combined_negative, \
#     vit_lite_7_4_32_in10, vit_lite_7_4_32_in10_negative, cct_14_7x2_224_negative, vit_lite_14_7_224, vit_lite_14_7_224_negative, \
#     vit_lite_14_7_224_combined_negative, vit_lite_7_7_224, vit_lite_7_7_224_negative, vit_lite_7_7_224_combined, \
#     vit_lite_7_7_224_combined_negative, cct_7_3x1_32_combined_negative

# from .vit import small_vit_c100, small_vit_c100_combined_negative, vit_base_16, vit_base_16_combined_negative, \
#     vit_small_16, vit_small_16_combined_negative, vit_small_16_pool, vit_small_16_pool_combined_negative
from .utils import get_model, _MODELS, benchmark_model

from .vit_new import new_vit, new_vit_negative