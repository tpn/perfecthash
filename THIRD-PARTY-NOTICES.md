# Third-party notices

PerfectHash is copyright (c) 2018-2026, Trent Nelson. The default project
license is [BSD-3-Clause](LICENSE). Individual files can carry different
terms, including Apache-2.0 SPDX headers. Keep the notices in those files.

This inventory covers material checked into the source tree, including
embedded copies used for code generation. Dependencies installed or fetched
at build or run time have their own licenses. Check the terms for the
material you distribute, including any generated files. Some entries below
have copyleft terms or restrictions that require separate review.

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
  these items. The files contain no explicit permissive grant for the
  Microsoft material.
- `src/PerfectHash/RngPhilox4x32.c` adapts `curand_philox4x32_x.h` from
  [cuRAND](https://developer.nvidia.com/curand). Copyright 2010-2014
  NVIDIA Corporation. All rights reserved. Its NVIDIA notice describes
  proprietary material and restricts reproduction and disclosure. Check
  the [NVIDIA notices](#nvidia) below, the applicable
  [CUDA license agreement](https://docs.nvidia.com/cuda/eula/index.html)
  and permissions before redistribution. The file also carries the
  [D. E. Shaw Research notice](#d-e-shaw-research) for
  [Random123](https://github.com/DEShawResearch/random123). That
  BSD-style grant applies to the D. E. Shaw material.

## Runtime and build files with separate terms

- [ReactOS runtime library](https://github.com/reactos/reactos/tree/master/sdk/lib/rtl)
  excerpts in `src/PerfectHash/mem.c` (David Welch) and
  `src/PerfectHash/unicode.c` (Alex Ionescu, Emanuele Aliberti and Gunnar
  Dalsnes) refer to upstream [COPYING](https://github.com/reactos/reactos/blob/master/COPYING)
  (GNU GPL v2). `src/PerfectHash/bitmap.c` (Timo Kreuzer, with local
  changes copyright (c) 2023 Trent Nelson) cites both that GPL and
  [COPYING.ARM](https://github.com/reactos/reactos/blob/master/COPYING.ARM)
  (two-clause BSD, copyright 2008 ReactOS Portable Systems Group).
  The latter reference is specific to the bitmap file.
- [Boilermake](https://github.com/dmoulding/boilermake) in
  `src/CompiledPerfectHashTable/Makefile` and its embedded template
  `src/PerfectHash/Makefile_Makefile_RawCString.h`. Copyright 2008, 2009,
  2010 Dan Moulding, Alan T. DeKok. The template carries the
  [GNU GPL v3](https://github.com/dmoulding/boilermake/blob/master/COPYING) or later.
- [CMake Converter](https://pypi.org/project/cmake-converter/2.2.0/)
  helpers in `src/cmake/Default.cmake`, `src/cmake/DefaultCXX.cmake`,
  `src/cmake/DefaultFortran.cmake` and the initial section of
  `src/cmake/Utils.cmake` match or adapt the 2.2.0 templates. Copyright
  (c) 2016-2020 Matthieu Estrada and Pavel Liavonau. The
  [converter source](https://github.com/pavelliavonau/cmakeconverter/blob/v2.2.0/cmake_converter/__init__.py)
  specifies the [GNU AGPL v3](https://github.com/pavelliavonau/cmakeconverter/blob/v2.2.0/LICENCE)
  or later. The templates lack individual license headers.
- The configuration helpers after “PerfectHash Customization” in
  `src/cmake/Utils.cmake` extend [Tsyvarev's 2018 Stack Overflow answer](https://stackoverflow.com/a/48900730)
  to additional compiler and linker settings.
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) requires
  attribution and share-alike licensing of adaptations.

For GPL and AGPL material, review the applicable requirements for license
copies, notices of changes and corresponding source. The AGPL also addresses
remote interaction with modified programs.

## Other source and examples

- [SQLite 3.51.2](https://www.sqlite.org/2026/sqlite-amalgamation-3510200.zip)
  in `examples/sqlite-online-jit/sqlite/` includes `sqlite3.c`, `sqlite3.h`
  and `sqlite3ext.h`. See [VERSION.txt](examples/sqlite-online-jit/sqlite/VERSION.txt).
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
- `src/PerfectHash/_strtod.c` adapts [Sprite strtod](https://github.com/OSPreservProject/sprite/blob/master/src/lib/c/stdlib/strtod.c).
  Copyright 1988 Regents of the University of California. Use, copying,
  modification and distribution are permitted without fee for any purpose.
  Retain the copyright notice in all copies.
- `src/PerfectHash/_pow.c` incorporates [fdlibm](https://www.netlib.org/fdlibm/)
  power, square root, copy-sign and scaling routines. Copyright (C) 1993
  and 2004 Sun Microsystems, Inc. Permission to use, copy, modify and
  distribute requires preserving the notices. The square root commentary
  credits a May 1986 draft by W. Kahan and K. C. Ng.
- `src/PerfectHash/_dtoa.c` adapts David M. Gay's [dtoa](https://www.netlib.org/fp/dtoa.c)
  via [CPython](https://github.com/python/cpython/blob/895c9c1d438367722f74f437fda96767d770662b/Python/dtoa.c),
  including work by Mark E. T. Dickinson and Eric V. Smith. PerfectHash
  replaced Python runtime dependencies with project headers, allocator
  calls and local definitions. See the [Lucent and Python notices](#dtoa).
- The saved output of `tqdm.tqdm??` in
  `notebooks/Scratch 6 - Generate BestGraphInfo CSV Output-Copy2.ipynb`
  includes the class source from [tqdm](https://github.com/tqdm/tqdm/blob/v4.31.1/LICENCE).
  The [MIT](#mit-license) portions credit Noam Yorav-Raphael (noamraph,
  2013), Google Inc. (2016) and other contributors. The contributions
  copyright (c) 2015-2019 Casper da Costa-Luis are subject to the
  [Mozilla Public License 2.0](https://mozilla.org/MPL/2.0/).
- Related projects by Trent Nelson include [Tracer](https://github.com/tpn/tracer)
  (copyright (c) 2017, source of `src/PerfectHash/SymbolLoader.c`) and
  [perfecthash-keys](https://github.com/tpn/perfecthash-keys) (copyright
  (c) 2018, `keys/HologramWorld-31016.keys`). Both upstream projects use
  the [MIT license](#mit-license).

## UI assets

The fonts in `ui/src/assets/fonts/` are bundled with the UI. Preserve
the applicable copyright and license texts with copies of the fonts.

- `EBGaramond-VariableFont_wght.ttf` and
  `EBGaramond-Italic-VariableFont_wght.ttf` are [EB Garamond](https://github.com/octaviopardo/EBGaramond12)
  1.001. Copyright 2017 The EB Garamond Project Authors. Designers Georg
  Duffner and Octavio Pardo. [SIL Open Font License 1.1](#sil-open-font-license-11).
- `Comic.Mono.Nerd.Font.Complete.ttf` and
  `Comic.Mono.Bold.Nerd.Font.Complete.ttf` identify [Comic Mono](https://github.com/dtinth/comic-mono-font/blob/master/LICENSE)
  0.1.1 and [Nerd Fonts 2.2.2](https://github.com/ryanoasis/nerd-fonts/blob/v2.2.2/LICENSE).
  The base font is [MIT](#mit-license), original work copyright (c) 2018
  Shannon Miwa, modified work copyright (c) 2019 dtinth. Nerd Fonts
  credits Ryan L McIntyre, copyright (c) 2014. Its patched-font notice
  refers to [OFL 1.1](#sil-open-font-license-11). Added glyphs have separate
  sources and terms.

The following sets correspond to character ranges in both Comic Mono
files and the [2.2.2 patcher](https://github.com/ryanoasis/nerd-fonts/blob/v2.2.2/font-patcher).
The patcher incorporates, scales or remaps glyphs. See the
[version-specific license audit](https://github.com/ryanoasis/nerd-fonts/blob/v2.2.2/license-audit.md)
and the individual projects. Check the applicable version and permissions
before redistributing these combinations, particularly Pomicons.

| Glyph source | Credit | Terms |
| --- | --- | --- |
| [Codicons](https://github.com/microsoft/vscode-codicons) | Microsoft Corporation | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Devicons](https://github.com/vorillaz/devicons) | vorillaz and contributors | MIT |
| [Font Awesome 4.7](https://github.com/FortAwesome/Font-Awesome/tree/v4.7.0) | Copyright Dave Gandy 2016 | OFL 1.1 for the font |
| [Font Awesome Extension](https://github.com/AndreLZGava/font-awesome-extension) | AndreLZGava | MIT per the 2.2.2 audit |
| [Font Logos](https://github.com/Lukas-W/font-logos/blob/v1.0.1/LICENSE) | Copyright (c) 2022 Lukas W | The Unlicense |
| [IEC Power Symbols](https://github.com/jloughry/Unicode) | Copyright (c) 2013 Joe Loughry | MIT |
| [Material Design Icons](https://github.com/Templarian/MaterialDesign) | Pictogrammers and contributors | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) for the font |
| [Octicons](https://github.com/primer/octicons) | Copyright 2012-2016 GitHub | MIT per the audit. [Earlier font releases](https://github.com/primer/octicons/blob/v3.5.0/LICENSE.txt) specify OFL 1.1 |
| [Pomicons](https://github.com/gabrielelana/pomicons) | Copyright (c) 2014 Davide Bignotti | The audit lists [CC BY-NC-ND 3.0](https://creativecommons.org/licenses/by-nc-nd/3.0/) and reports author consent. The [later OFL notice](https://github.com/gabrielelana/pomicons/blob/master/LICENSE) credits Gabriele Lana (2021) and reserves the name Pomicons |
| [Powerline Symbols](https://github.com/ryanoasis/nerd-fonts/blob/v2.2.2/src/glyphs/powerline-symbols/LICENSE.txt) | Copyright 2013 Kim Silkebækken and other contributors | MIT |
| [Powerline Extra Symbols](https://github.com/ryanoasis/powerline-extra-symbols) | Copyright (c) 2016 Ryan L McIntyre | MIT |
| [Seti UI](https://github.com/jesseweed/seti-ui) and custom glyphs | Copyright (c) 2014 Jesse Weed, with additions by Nerd Fonts contributors | MIT per the audit |
| [Weather Icons](https://github.com/erikflowers/weather-icons) | Erik Flowers and Lukas Bischoff | OFL 1.1 |

## Other asset provenance

- `ui/src/assets/images/parallelopedia-ui-bg-light1.png` came with the
  [UI import](https://github.com/tpn/perfecthash/commit/b393f793ba188f0e4c12f0827c942c6238be3da4).
  Its C2PA metadata identifies ChatGPT and GPT-4o. No separate copyright
  or license is recorded for this image.
- `data/mshtml-37209.keys` and `data/mshtml-37209.txt` contain numeric
  keys. See [sample key generation](notebooks/Scratch%201%20-%20Sample%20Key%20Generation.ipynb).
  The text and binary files encode the same 37,209 integers and carry no
  separate license notice.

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

### NVIDIA

Copyright 2010-2014 NVIDIA Corporation. All rights reserved.
The following disclaimer and U.S. Government End Users notice accompany
the cuRAND material in `src/PerfectHash/RngPhilox4x32.c`.

```text
NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  THEY ARE
PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
OF THESE LICENSED DELIVERABLES.

U.S. Government End Users.  These Licensed Deliverables are a
"commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
1995), consisting of "commercial computer software" and "commercial
computer software documentation" as such terms are used in 48
C.F.R. 12.212 (SEPT 1995) and are provided to the U.S. Government
only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
U.S. Government End Users acquire the Licensed Deliverables with
only those rights set forth herein.
```

### D. E. Shaw Research

```text
Copyright 2010-2011, D. E. Shaw Research.
   All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright
 notice, this list of conditions, and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright
 notice, this list of conditions, and the following disclaimer in the
 documentation and/or other materials provided with the distribution.

 * Neither the name of D. E. Shaw Research nor the names of its
 contributors may be used to endorse or promote products derived from
 this software without specific prior written permission.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
