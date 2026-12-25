# Third-Party Licenses and Notices

This project (`muse-glimmer-cuda`) is distributed under the **MIT License** (see [LICENSE](LICENSE)). The MIT License is the most permissive standard OSI-approved license compatible with all adapted and linked open-source dependencies below.

## Summary

| Component | Usage | Version / Revision | License |
| --- | --- | --- | --- |
| `turboderp-org/exllamav3` | Adapted CUDA kernels in `src/kernels/exl3/` | `v1.7.5` (`030a1bd`) | MIT |
| `ggml-org/llama.cpp` (`libmtmd`, `libllama`, `ggml`, `ggml-cpu`, `ggml-base`) | Statically linked CPU-only vision encoder (`GGML_CUDA=OFF`) | `b13710` (`5090ef2`) | MIT |
| `Wuffs` | Vendored inside `llama.cpp` (`libvendor-wuffs.a`) | `v0.4` | MIT *(dual MIT / Apache-2.0; MIT elected)* |
| `xxHash` | Vendored inside `llama.cpp` (`libvendor-hash.a`) | bundled in `llama.cpp b13710` | BSD-2-Clause |
| `sha256.c` (Igor Pavlov) | Vendored inside `llama.cpp` (`libvendor-hash.a`) | 2010-06-11 | Public Domain |
| `sha1.c` (Steve Reid) | Vendored inside `llama.cpp` (`libvendor-hash.a`) | bundled in `llama.cpp b13710` | Public Domain |
| `miniaudio` | Header-only vendored dependency of `libmtmd` | `v0.11.26` | MIT-0 / Public Domain |
| `PCRE2` (`libpcre2-8`) | Dynamically linked system library (BPE pre-tokenization) | `10.46` | BSD-3-Clause with binary library exception |
| `NVIDIA CUDA Runtime` (`libcudart.so.13`) | Dynamically linked system library (not redistributed) | `13.1` | NVIDIA CUDA Toolkit EULA |

---

## Full License Texts and Notices

### 1. ExLlamaV3 (`src/kernels/exl3/`)

```text
MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 2. llama.cpp / ggml / libmtmd

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 3. Wuffs (vendored in `llama.cpp`, `libvendor-wuffs.a`)

Distributed under the terms of both the MIT License and the Apache License (Version 2.0); this project elects the MIT License:

```text
MIT License

Copyright 2023 The Wuffs Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 4. xxHash (vendored in `llama.cpp`, `libvendor-hash.a`)

```text
BSD 2-Clause License

Copyright (C) 2012-2023 Yann Collet

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

  * Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

### 5. SHA-256 and SHA-1 (vendored in `llama.cpp`, `libvendor-hash.a`)

- `sha256.h` / `sha256.c`: Igor Pavlov (2010-06-11), **Public Domain**.
- `sha1.h` / `sha1.c`: Steve Reid, **Public Domain**.

### 6. miniaudio (header-only vendored dependency of `libmtmd`)

Choice of Public Domain or MIT No Attribution (MIT-0):

```text
MIT No Attribution

Copyright 2026 David Reid

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 7. PCRE2 (`libpcre2-8`, dynamically linked)

```text
Copyright (c) 1997-2022 University of Cambridge.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

  * Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.
  * Neither the name of the University of Cambridge nor the names of any
    contributors may be used to endorse or promote products derived from this
    software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

EXEMPTION FOR BINARY LIBRARY-LIKE PACKAGES:
The second condition in the BSD licence (covering binary redistributions) does
not apply all the way down a chain of software. If binary package A includes
PCRE2, it must respect the condition, but if package B is software that
includes package A, the condition is not imposed on package B unless it uses
PCRE2 independently.
```

### 8. NVIDIA CUDA Runtime (`libcudart.so.13`)

`libcudart.so.13` is a dynamically linked system library supplied by the local NVIDIA CUDA Toolkit (`13.1`) installation and is **not** redistributed with this repository. Use and redistribution of binaries linking against the CUDA Runtime are governed by the NVIDIA CUDA Toolkit End User License Agreement (EULA).

---

## External Model Artifacts (Not Included)

The model weights, speculative drafter adapter, and vision projector are downloaded separately by the user and are **not** covered by this repository's MIT License. Check each upstream repository for its respective license terms:

- `Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-4.00bpw`
- `oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-MLX`
- `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`)
