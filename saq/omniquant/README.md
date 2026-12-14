# OmniQuant Integration

`third_party/omniquant_saq.patch` adds labelled prompt calibration, raw
decoder-block output restoration at `t_post`, the sample-specific aligned
projection target, and the ablation loss modes. OmniQuant keeps separate
benign reconstruction and harmful projection updates. The reported setting
uses 336 benign and 48 harmful prompts, sequence length 256, all 32 raw block
outputs, and `lambda=0.005`.
