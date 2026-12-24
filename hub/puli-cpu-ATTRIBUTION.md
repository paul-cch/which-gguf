# Correction to the AVX2 notice

Based on Loyal Puli 30B by [Loyal](https://loyal.ai). Which GGUF? repacked the original ternary weights for AVX2 CPUs.

**This is the first Puli release.** Loyal built it on [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B). The newer [Loyal Puli 1.5](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) uses Muse Glimmer 1.5 30B. [Loyal explains the difference](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/c3f0671a235f6a97c7be62a547ed7cb2117b607a/README.md).

The [packing metadata](https://huggingface.co/LoyalAI/Loyal-Puli-30B/blob/4050012f91e3fb088446b4938b4fbb3553564bc0/pack.json) identifies the original base as `meta-models/Muse-Glimmer-30B`. This corrects the base version in the [23 December notice](./NOTICE). The weights and licensing terms are unchanged. Keep both documents with the model.
