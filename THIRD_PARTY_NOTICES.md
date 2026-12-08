# Third-Party Notices

This repository incorporates or derives from the following open-source projects and standards:

## 1. GGML / llama.cpp (MIT License)
`src/hex_quants.h` and the K-quant block unpacking routines (`Q4_K`, `Q5_K`, `Q6_K`) in `src/hexengine.c` follow the block formats and reference dequantization layout of `ggml-quants.c` from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

> Copyright (c) 2023-2026 The ggml authors  
> Licensed under the MIT License.

## 2. Unicode Character Database 16.0.0 (Unicode License v3)
`src/hex_unicode_tables.h` contains character category tables generated from the Unicode Character Database (Unicode 16.0.0).

> Copyright © 1991-2026 Unicode, Inc.  
> Distributed under the Unicode License v3 (https://www.unicode.org/license.txt).

## 3. International Components for Unicode — ICU (Unicode License)
`runtime/cohere2.c` dynamically links against the system `libicuuc` library for Unicode NFKC normalization and case folding.

> Copyright © 2016 and later: Unicode, Inc. and others.  
> Licensed under the Unicode License.
