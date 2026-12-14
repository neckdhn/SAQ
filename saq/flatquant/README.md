# FlatQuant Integration

`third_party/flatquant_saq.patch` adds JSON calibration and SAQ to the native
block-wise transform optimization. Each update explicitly pairs a benign and
a harmful minibatch. Both branches use the actual quantized upstream input;
their combined loss receives FlatQuant's detached total-loss normalization.
The reported W4A16 setting uses batch size 8, 10 epochs, and `lambda=4e-5`.
