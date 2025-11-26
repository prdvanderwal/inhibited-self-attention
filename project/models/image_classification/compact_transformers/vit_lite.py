import torch.nn as nn

from project.models.image_classification.compact_transformers.utils.transformers import TransformerClassifier
from project.models.image_classification.compact_transformers.utils.tokenizer import Tokenizer

from project.models.image_classification.utils import register_model


class ViTLite(nn.Module):
    def __init__(self,
                 img_size=224,
                 embedding_dim=768,
                 n_input_channels=3,
                 kernel_size=16,
                 dropout=0.,
                 attention_dropout=0.1,
                 stochastic_depth=0.1,
                 num_layers=14,
                 num_heads=6,
                 mlp_ratio=4.0,
                 num_classes=1000,
                 positional_embedding='learnable',
                 neg_attention=False,
                 combined=False,
                 *args, **kwargs):
        super(ViTLite, self).__init__()
        assert img_size % kernel_size == 0, f"Image size ({img_size}) has to be" \
                                            f"divisible by patch size ({kernel_size})"
        self.tokenizer = Tokenizer(n_input_channels=n_input_channels,
                                   n_output_channels=embedding_dim,
                                   kernel_size=kernel_size,
                                   stride=kernel_size,
                                   padding=0,
                                   max_pool=False,
                                   activation=None,
                                   n_conv_layers=1,
                                   conv_bias=True)

        self.classifier = TransformerClassifier(
            sequence_length=self.tokenizer.sequence_length(n_channels=n_input_channels,
                                                           height=img_size,
                                                           width=img_size),
            embedding_dim=embedding_dim,
            seq_pool=False,
            dropout=dropout,
            attention_dropout=attention_dropout,
            stochastic_depth=stochastic_depth,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_classes=num_classes,
            positional_embedding=positional_embedding,
            neg_attention=neg_attention,
            combined=combined
        )

    def forward(self, x):
        x = self.tokenizer(x)
        return self.classifier(x)


def _vit_lite(arch, pretrained, progress,
              num_layers, num_heads, mlp_ratio, embedding_dim,
              positional_embedding='learnable',
              kernel_size=4, neg_attention=False, combined=False,  *args, **kwargs):
    model = ViTLite(num_layers=num_layers,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    embedding_dim=embedding_dim,
                    kernel_size=kernel_size,
                    positional_embedding=positional_embedding,
                    neg_attention=neg_attention,
                    combined=combined,
                    *args, **kwargs)

    assert not pretrained, 'Pretrained models not supported for ViT Lite'

    return model


def vit_2(*args, **kwargs):
    return _vit_lite(num_layers=2, num_heads=2, mlp_ratio=1, embedding_dim=128,
                     *args, **kwargs)


def vit_4(*args, **kwargs):
    return _vit_lite(num_layers=4, num_heads=2, mlp_ratio=1, embedding_dim=128,
                     *args, **kwargs)


def vit_6(*args, **kwargs):
    return _vit_lite(num_layers=6, num_heads=4, mlp_ratio=2, embedding_dim=256,
                     *args, **kwargs)


def vit_7(*args, **kwargs):
    return _vit_lite(num_layers=7, num_heads=4, mlp_ratio=2, embedding_dim=256,
                     *args, **kwargs)


def vit_14(*args, **kwargs):
    return _vit_lite(num_layers=14, num_heads=6, mlp_ratio=3, embedding_dim=384,
                     *args, **kwargs)




@register_model(dataset='c', name='vit_lite_7_4_32')
def vit_lite_7_4_32(pretrained=False, progress=False,
                    img_size=32, positional_embedding='learnable', num_classes=10,
                    *args, **kwargs):
    return vit_7('vit_7_4_32', pretrained, progress,
                 kernel_size=4,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes,
                 *args, **kwargs)


@register_model(dataset='c', name='vit_lite_7_4_32_negative')
def vit_lite_7_4_32_negative(pretrained=False, progress=False,
                    img_size=32, positional_embedding='learnable', num_classes=10,
                    *args, **kwargs):
    return vit_7('vit_7_4_32_negative', pretrained, progress,
                 kernel_size=4,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True,
                 *args, **kwargs)

@register_model(dataset='c', name='vit_lite_7_4_32_combined_negative')
def vit_lite_7_4_32_combined_negative(pretrained=False, progress=False,
                    img_size=32, positional_embedding='learnable', num_classes=10,
                    *args, **kwargs):
    return vit_7('vit_7_4_32_negative', pretrained, progress,
                 kernel_size=4,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True, combined=True,
                 *args, **kwargs)

@register_model(dataset='in10', name='vit_lite_7_4_32_in10')
def vit_lite_7_4_32_in10(pretrained=False, progress=False,
                    img_size=32, positional_embedding='learnable', num_classes=10,
                    *args, **kwargs):
    return vit_7('in', pretrained, progress,
                 kernel_size=4,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes,
                 *args, **kwargs)


@register_model(dataset='in10', name='vit_lite_7_4_32_in10_negative')
def vit_lite_7_4_32_in10_negative(pretrained=False, progress=False,
                    img_size=32, positional_embedding='learnable', num_classes=10,
                    *args, **kwargs):
    return vit_7('vit_7_4_32_negative', pretrained, progress,
                 kernel_size=4,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True,
                 *args, **kwargs)

@register_model(dataset='tin', name='vit_lite_7_4_64')
def vit_lite_7_4_64(pretrained=False, progress=False,
                    img_size=64, positional_embedding='learnable', num_classes=200,
                    *args, **kwargs):
    return vit_7('vit_7_4_32', pretrained, progress,
                 kernel_size=4,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes,
                 *args, **kwargs)

@register_model(dataset='tin', name='vit_lite_7_4_64_negative')
def vit_lite_7_4_64_negative(pretrained=False, progress=False,
                    img_size=64, positional_embedding='learnable', num_classes=200,
                    *args, **kwargs):
    return vit_7('vit_7_4_32_negative', pretrained, progress,
                 kernel_size=4,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True,
                 *args, **kwargs)


@register_model(dataset='in', name='vit_lite_14_7_224')
def vit_lite_14_7_224(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=1000,
                    *args, **kwargs):
    return vit_14('vit_14_7_224', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=False,
                 *args, **kwargs)

@register_model(dataset='in200', name='vit_lite_14_7_224_negative')
def vit_lite_14_7_224_negative(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=200,
                    *args, **kwargs):
    return vit_14('vit_14_7_224_negative', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True,
                 *args, **kwargs)

@register_model(dataset='in', name='vit_lite_14_7_224_combined_negative')
def vit_lite_14_7_224_combined_negative(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=200,
                    *args, **kwargs):
    return vit_14('vit_14_7_224_negative', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True, combined=True,
                 *args, **kwargs)

@register_model(dataset='in200', name='vit_lite_7_7_224')
def vit_lite_7_7_224(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=200,
                    *args, **kwargs):
    return vit_7('vit_7_7_224', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=False,
                 *args, **kwargs)

@register_model(dataset='in200', name='vit_lite_7_7_224_negative')
def vit_lite_7_7_224_negative(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=200,
                    *args, **kwargs):
    return vit_7('vit_7_7_224_negative', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True,
                 *args, **kwargs)

@register_model(dataset='in200', name='vit_lite_7_7_224_combined')
def vit_lite_7_7_224_combined(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=200,
                    *args, **kwargs):
    return vit_7('vit_7_7_224', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=False,combined=True,
                 *args, **kwargs)

@register_model(dataset='in200', name='vit_lite_7_7_224_combined_negative')
def vit_lite_7_7_224_combined_negative(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=200,
                    *args, **kwargs):
    return vit_7('vit_7_7_224_negative', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True, combined=True,
                 *args, **kwargs)

@register_model(dataset='sun397', name='vit_lite_7_7_224')
def vit_lite_7_7_224(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=397,
                    *args, **kwargs):
    return vit_7('vit_7_7_224', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=False,
                 *args, **kwargs)

@register_model(dataset='sun397', name='vit_lite_7_7_224_combined_negative')
def vit_lite_7_7_224_combined_negative(pretrained=False, progress=False,
                    img_size=224, positional_embedding='learnable', num_classes=397,
                    *args, **kwargs):
    return vit_7('vit_7_7_224_negative', pretrained, progress,
                 kernel_size=7,
                 img_size=img_size, positional_embedding=positional_embedding,
                 num_classes=num_classes, neg_attention=True, combined=True,
                 *args, **kwargs)


if __name__ == '__main__':
    from project.models.image_classification.utils import benchmark_model
    model_classes = [
        ViTLite
    ]
    for _model_class in model_classes:
        print(f'Checking {_model_class.__name__}...')
        print(benchmark_model(_model_class(num_classes=1000), (3, 224, 224)))
