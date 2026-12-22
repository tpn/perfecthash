# Third-party notices

PerfectHash is copyright (c) 2018-2026, Trent Nelson. The default project
license is [BSD-3-Clause](LICENSE). Individual files can carry different
terms, including Apache-2.0 SPDX headers. Keep the notices in those files.

This inventory covers material checked into the source tree, including
embedded copies used for code generation. Dependencies installed or fetched
at build or run time have their own licenses. Check the terms for the
material you distribute, including any generated files. Some entries below
have copyleft terms or restrictions that require separate review.

## Project files under Apache 2.0

The files marked with the [Apache 2.0](#apache-license-20) SPDX identifier
are copyright (c) 2026 Trent Nelson. These include marked examples,
scripts and tests, as well as the following files.

- The UI and guide workflows in `.github/workflows/ui.yml` and
  `.github/workflows/docs.yml`
- Under `ui/src/`, the modules `buildSettings.js`, `command.js`, `hashes.js`,
  `pages/user/createCommand.js`, `useBuildSettings.js`, `usePlatform.js`
  and `useRunningCommand.js`
- The UI test `ui/tests/runner.spec.js`
- Under `docs/guide/`, the files `_quarto.yml`, `assets/ph-advisor.css`,
  `assets/ph-advisor.js`, `assets/favicon.svg`, `assets/site-analytics.js`, `perfecthash.scss`,
  `theme-dark.scss` and `theme-light.scss`
- `include/PerfectHash/PerfectHashCudaDeviceView.cuh` and
  `include/PerfectHash/PerfectHashOnlineJitCudaRuntime.cuh`
- `src/PerfectHash/Downsize128.c` and `src/PerfectHash/PerfectHashCompatView.h`
- `src/PerfectHashCuda/Coverage.cu` and `src/PerfectHashCuda/Coverage.cuh`
- `src/PerfectHashCuda/PilotMphfCuda.cu` and `src/PerfectHashCuda/PilotMphfCuda.cuh`

To list all marked paths in a source checkout, run

```sh
git grep -l 'SPDX-License-Identifier:[ ]*Apache-2.0'
```

## Microsoft and NVIDIA material

- `include/PerfectHash/no_sal2.h` and its embedded copy
  `src/PerfectHash/no_sal2_CHeader_RawCString.h` contain Microsoft
  [SAL](https://learn.microsoft.com/en-us/cpp/code-quality/understanding-sal)
  compatibility macros. Copyright (c) Microsoft Corporation. All rights
  reserved. The generator can emit the header and include its contents in
  the C++ unity source.
- `include/PerfectHash/PerfectHashEvents.h` is
  [Message Compiler](https://learn.microsoft.com/en-us/windows/win32/wes/message-compiler--mc-exe-)
  output from `src/PerfectHash/PerfectHashEvents.man`. Its header credits
  Microsoft Corporation, all rights reserved.
- `src/PerfectHash/Rtl.h` identifies the doubly linked list helpers as
  an excerpt from Microsoft's [ntddk.h](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntddk/).

Check the applicable Microsoft SDK, WDK or tool license for each of
these three items. The files contain no explicit permissive grant for
the Microsoft material.

- `src/PerfectHash/Cu.h` declares [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html)
  types and result codes. `src/PerfectHash/CuDeviceAttributes.h` maps
  device attribute identifiers. The optional CUDA solver uses cuRAND
  from the installed toolkit. See NVIDIA Corporation's
  [CUDA Toolkit terms](https://docs.nvidia.com/cuda/eula/index.html).

## Other source and examples

- [SQLite 3.51.2](https://www.sqlite.org/2026/sqlite-amalgamation-3510200.zip)
  in `examples/sqlite-online-jit/sqlite/` includes `sqlite3.c`, `sqlite3.h`
  and `sqlite3ext.h`. See [VERSION.txt](https://github.com/tpn/perfecthash/blob/main/examples/sqlite-online-jit/sqlite/VERSION.txt).
  The authors [dedicated the code to the public domain](https://sqlite.org/copyright.html).
  It can be used, modified and redistributed for any purpose.
- [Portable Snippets](https://github.com/nemequ/portable-snippets/blob/master/debug-trap/debug-trap.h)
  in `include/PerfectHash/debugbreak.h`. Evan Nemerson and contributors
  waive rights to the extent permitted by law under
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
- [C-Thread-Pool](https://github.com/Pithikos/C-Thread-Pool) in
  `src/PerfectHash/thpool.c` and `src/PerfectHash/thpool.h`.
  Copyright (c) 2016 Johan Hanssen Seferidis. [MIT](#mit-license).
- [BS thread pool 3.3.0](https://github.com/bshoshany/thread-pool/tree/v3.3.0)
  in `src/PerfectHash/BS_thread_pool_light.hpp`.
  Copyright (c) 2022 Barak Shoshany. [MIT](#mit-license).
- [NetBSD nbperf](https://github.com/NetBSD/src/tree/trunk/usr.bin/nbperf)
  inspired `src/PerfectHash/GraphImpl2.c` and contributed to
  `src/PerfectHash/GraphImpl3.c`. Both preserve the
  [two-clause BSD notice](#netbsd) crediting Joerg Sonnenberger.
- `src/PerfectHash/Graph.c` adapts the 53-bit fraction calculation from
  Isaku Wada's `genrand_res53` in [mt19937ar.c](https://www.math.sci.hiroshima-u.ac.jp/m-mat/MT/MT2002/CODES/mt19937ar.c).
  See the [three-clause BSD notice](#mt19937).
- `src/PerfectHash/RngPhilox4x32.c` is the project's BSD-3-Clause
  implementation of Philox-4x32-10, based on section 4.3 of
  [Salmon et al. (SC11)](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf).
  `rust/perfecthash-sys/tests/Philox.c` uses the first four words of the
  [Random123 zero vector](https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors)
  as a reference.
- `src/PerfectHash/_strtod.c` adapts [Sprite strtod](https://github.com/OSPreservProject/sprite/blob/master/src/lib/c/stdlib/strtod.c).
  Copyright 1988 Regents of the University of California. Use, copying,
  modification and distribution are permitted without fee for any purpose.
  Retain the [copyright notice](#sprite) in all copies.
- `src/PerfectHash/_pow.c` incorporates [fdlibm](https://www.netlib.org/fdlibm/)
  power, square root, copy-sign and scaling routines. Copyright (C) 1993
  and 2004 Sun Microsystems, Inc. Permission to use, copy, modify and
  distribute requires preserving the [Sun notices](#fdlibm). The square
  root commentary credits a May 1986 draft by W. Kahan and K. C. Ng.
- `src/PerfectHash/_dtoa.c` adapts David M. Gay's [dtoa](https://www.netlib.org/fp/dtoa.c)
  via [CPython](https://github.com/python/cpython/blob/895c9c1d438367722f74f437fda96767d770662b/Python/dtoa.c),
  including work by Mark E. T. Dickinson and Eric V. Smith. PerfectHash
  replaced Python runtime dependencies with project headers, allocator
  calls and local definitions. See the [Lucent and Python notices](#dtoa).
- Related projects by Trent Nelson include [Tracer](https://github.com/tpn/tracer)
  (copyright (c) 2017, source of `src/PerfectHash/SymbolLoader.c`) and
  [perfecthash-keys](https://github.com/tpn/perfecthash-keys) (copyright
  (c) 2018, `keys/HologramWorld-31016.keys` from its
  [sys32 collection](https://github.com/tpn/perfecthash-keys/blob/master/sys32/HologramWorld-31016.keys)).
  Both upstream projects use the [MIT license](#mit-license).

## UI assets

The fonts in `ui/src/assets/fonts/` are bundled with the UI. Preserve
the applicable copyright and license texts with copies of the fonts.

- `EBGaramond-VariableFont_wght.ttf` and
  `EBGaramond-Italic-VariableFont_wght.ttf` are [EB Garamond](https://github.com/octaviopardo/EBGaramond12)
  1.001. Copyright 2017 The EB Garamond Project Authors. Designers Georg
  Duffner and Octavio Pardo. [SIL Open Font License 1.1](#sil-open-font-license-11).
- `ComicMono.ttf` and `ComicMono-Bold.ttf` are the original
  [Comic Mono fonts](https://github.com/dtinth/comic-mono-font/tree/13eb162648d01d61ece424088dbf750ec80a1a62).
  Original work copyright (c) 2018 Shannon Miwa, modified work
  copyright (c) 2019 dtinth. [MIT](#mit-license).

## Other asset provenance

- `src/PerfectHash/NtThreadpool.h` describes private NT thread pool
  structures. Neither the header nor the [commit that added it](https://github.com/tpn/perfecthash/commit/a293e15dfe79284b5431fe546ce5d470968e1dff)
  identifies an upstream source or a separate copyright or license.
- The [historical Intel IACA markers](https://github.com/tpn/perfecthash/commit/549b69c16d118f57284de5b84943d5835fa58693)
  in `include/PerfectHash/PerfectHash.h`, `include/PerfectHash/CompiledPerfectHash.h`
  and `include/PerfectHash/PerfectHash.inc` use the analyzer's start and end
  conventions. The compiled table header is also embedded in
  `src/PerfectHash/CompiledPerfectHash_CHeader_RawCString.h`.
  The source tree does not include the analyzer or its marker header.
- `ui/src/assets/images/parallelopedia-ui-bg-light1.png` came with the
  [UI import](https://github.com/tpn/perfecthash/commit/b393f793ba188f0e4c12f0827c942c6238be3da4).
  Its C2PA metadata identifies ChatGPT and GPT-4o. No separate copyright
  or license is recorded for this image.
- `data/mshtml-37209.keys` and `data/mshtml-37209.txt` contain numeric
  keys. The [sample notebook](https://github.com/tpn/perfecthash/blob/main/notebooks/Scratch%201%20-%20Sample%20Key%20Generation.ipynb)
  adds random offsets to values from `mshtml.txt`. The text and binary
  fixtures encode the same 37,209 integers and carry no separate license
  notice. The [historical Windows extractor](https://github.com/tpn/perfecthash/blob/186aa3f013e4af6a492839435ff7539f2763e52b/python/perfecthash/commands.py#L49-L100)
  collected Control Flow Guard target offsets. The mshtml and HologramWorld
  fixtures do not record the source binary versions.

## Selected license texts and notices

### MIT license

The following terms apply to the components identified as MIT above, with
the respective copyright notices given there.

```text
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

### SIL Open Font License 1.1

```text
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

### dtoa

```text
The author of this software is David M. Gay.

Copyright (c) 1991, 2000, 2001 by Lucent Technologies.

Permission to use, copy, modify, and distribute this software for any
purpose without fee is hereby granted, provided that this entire notice
is included in all copies of any software which is or includes a copy
or modification of this software and in all copies of the supporting
documentation for such software.

THIS SOFTWARE IS BEING PROVIDED "AS IS", WITHOUT ANY EXPRESS OR IMPLIED
WARRANTY.  IN PARTICULAR, NEITHER THE AUTHOR NOR LUCENT MAKES ANY
REPRESENTATION OR WARRANTY OF ANY KIND CONCERNING THE MERCHANTABILITY
OF THIS SOFTWARE OR ITS FITNESS FOR ANY PARTICULAR PURPOSE.
```

[CPython license at the imported revision](https://github.com/python/cpython/blob/895c9c1d438367722f74f437fda96767d770662b/LICENSE)

```text
PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2
--------------------------------------------

1. This LICENSE AGREEMENT is between the Python Software Foundation
("PSF"), and the Individual or Organization ("Licensee") accessing and
otherwise using this software ("Python") in source or binary form and
its associated documentation.

2. Subject to the terms and conditions of this License Agreement, PSF
hereby grants Licensee a nonexclusive, royalty-free, world-wide
license to reproduce, analyze, test, perform and/or display publicly,
prepare derivative works, distribute, and otherwise use Python alone
or in any derivative version, provided, however, that PSF's License
Agreement and PSF's notice of copyright, i.e., "Copyright (c) 2001,
2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012,
2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020 Python Software
Foundation; All Rights Reserved" are
retained in Python alone or in any derivative version prepared by
Licensee.

3. In the event Licensee prepares a derivative work that is based on
or incorporates Python or any part thereof, and wants to make
the derivative work available to others as provided herein, then
Licensee hereby agrees to include in any such work a brief summary of
the changes made to Python.

4. PSF is making Python available to Licensee on an "AS IS"
basis.  PSF MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, PSF MAKES NO AND
DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF PYTHON WILL NOT
INFRINGE ANY THIRD PARTY RIGHTS.

5. PSF SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF PYTHON
FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR LOSS AS
A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING PYTHON,
OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF THE POSSIBILITY THEREOF.

6. This License Agreement will automatically terminate upon a material
breach of its terms and conditions.

7. Nothing in this License Agreement shall be deemed to create any
relationship of agency, partnership, or joint venture between PSF and
Licensee.  This License Agreement does not grant permission to use PSF
trademarks or trade name in a trademark sense to endorse or promote
products or services of Licensee, or any third party.

8. By copying, installing or otherwise using Python, Licensee
agrees to be bound by the terms and conditions of this License
Agreement.
```

### NetBSD

```text
Copyright (c) 2009 The NetBSD Foundation, Inc.
All rights reserved.

This code is derived from software contributed to The NetBSD Foundation
by Joerg Sonnenberger.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE
COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED
AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
SUCH DAMAGE.
```

### MT19937

```text
Copyright (C) 1997 - 2002, Makoto Matsumoto and Takuji Nishimura,
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

 1. Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

 2. Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in the
    documentation and/or other materials provided with the distribution.

 3. The names of its contributors may not be used to endorse or promote
    products derived from this software without specific prior written
    permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Sprite

```text
Copyright 1988 Regents of the University of California
Permission to use, copy, modify, and distribute this
software and its documentation for any purpose and without
fee is hereby granted, provided that the above copyright
notice appear in all copies.  The University of California
makes no representations about the suitability of this
software for any purpose.  It is provided "as is" without
express or implied warranty.
```

### fdlibm

```text
Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.

Developed at SunSoft, a Sun Microsystems, Inc. business.
Permission to use, copy, modify, and distribute this
software is freely granted, provided that this notice
is preserved.

Copyright (C) 2004 by Sun Microsystems, Inc. All rights reserved.

Permission to use, copy, modify, and distribute this
software is freely granted, provided that this notice
is preserved.
```

### Apache License 2.0

```text

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
