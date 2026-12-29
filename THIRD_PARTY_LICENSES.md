# Third-Party Licenses and Notices

This project (`muse-glimmer-cuda`) is distributed under the **MIT License** (see [LICENSE](LICENSE)). The MIT License is the most permissive standard OSI-approved license compatible with all adapted and linked open-source dependencies below.

## Summary

| Component | Usage | Version / Revision | License |
| --- | --- | --- | --- |
| `Kryzern/ember-engine` | Adapted universal EXL3 trellis/wide-INT8, DFlash-2, `1b_r24` draft `lm_head`, `Q4_0` hybrid KV, and Tensor-Core attention design in `src/kernels/` and `src/engine/` | `v2.2.0` | MIT |
| `turboderp-org/exllamav3` | EXL3 MCG `mul1` trellis quantization specification and Hadamard rotation conventions | `v1.7.5` | MIT |
| `nothings/stb` (`stb_image.h`) | Header-only image decoding fetched at CMake configure time into `third_party/stb/` | upstream `master` | Public Domain / MIT |
| `PCRE2` (`libpcre2-8`) | Dynamically linked system library (BPE pre-tokenization) | `10.46` | BSD-3-Clause with binary library exception |
| `NVIDIA CUDA Runtime` (`libcudart`) | Dynamically linked (`libcudart.so.13`) by default, or statically linked (`libcudart_static.a`) in portable CI release binaries (`-DMGE_STATIC_CUDART=ON`) | `13.1` | NVIDIA CUDA Toolkit EULA (Attachment A) |

---

## Full License Texts and Notices

### 1. Ember Engine (`Kryzern/ember-engine`)

```text
MIT License

Copyright (c) 2026 Kryzern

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

### 2. ExLlamaV3 (`turboderp-org/exllamav3`)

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

### 3. `stb_image.h` (`nothings/stb`)

Dual-licensed under the Public Domain (Unlicense) and the MIT License; this project elects the MIT License:

```text
MIT License

Copyright (c) 2017 Sean Barrett

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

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

### 4. PCRE2 (`libpcre2-8`, dynamically linked)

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
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE,
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

EXEMPTION FOR BINARY LIBRARY-LIKE PACKAGES:
The second condition in the BSD licence (covering binary redistributions) does
not apply all the way down a chain of software. If binary package A includes
PCRE2, it must respect the condition, but if package B is software that
includes package A, the condition is not imposed on package B unless it uses
PCRE2 independently.
```

### 5. NVIDIA CUDA Runtime (`libcudart`)

In default local builds, `libcudart.so.13` is dynamically linked from the local NVIDIA CUDA Toolkit (`13.1`) installation and is not redistributed with the source repository. Portable release binaries built with `-DMGE_STATIC_CUDART=ON` statically link `libcudart_static.a` in accordance with the redistributable runtime provisions (Attachment A) of the NVIDIA CUDA Toolkit End User License Agreement (EULA). Use and redistribution of binaries linking against the CUDA Runtime are governed by the NVIDIA CUDA Toolkit EULA.

---

## External Model Artifacts (Not Included)

The model weights, DFlash-2 drafter, and EXL3 vision shard are downloaded separately by the user and are **not** covered by this repository's MIT License. Check each upstream repository for its respective license terms:

- `Honkware/Muse-Glimmer-1.5-30B-exl3-HQ-4.00bpw`
- `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw`
- `Kryzern/Ember-Glimmer-1.5-30B` (`model-vision-exl3.safetensors`)
