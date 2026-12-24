;/*++
;
;Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>
;
;Module Name:
;
;    PerfectHashErrors.h
;
;Abstract:
;
;    This is the public header file for status codes used by the perfect hash
;    library.  It is automatically generated from the messages defined in the
;    file src/PerfectHash/PerfectHashErrors.mc by the helper batch script named
;    src/PerfectHash/run-mc.bat (which must be run whenever the .mc file (or
;    the PerfectHashEvents.man file) is changed).
;
;--*/

MessageIdTypedef=HRESULT
SeverityNames=(Success=0x0:PH_SEVERITY_SUCCESS
               Informational=0x1:PH_SEVERITY_INFORMATIONAL
               Warning=0x2:PH_SEVERITY_WARNING
               Fail=0x3:PH_SEVERITY_FAIL)
FacilityNames=(ITF=0x4:PH_FACILITY_ITF)
LanguageNames=(English=0x409:English)

MessageId=0x001
Severity=Success
Facility=ITF
SymbolicName=PH_S_GRAPH_SOLVED
Language=English
Graph solved.
.

MessageId=0x002
Severity=Success
Facility=ITF
SymbolicName=PH_S_GRAPH_NOT_SOLVED
Language=English
Graph not solved.
.

MessageId=0x003
Severity=Success
Facility=ITF
SymbolicName=PH_S_CONTINUE_GRAPH_SOLVING
Language=English
Continue graph solving.
.

MessageId=0x004
Severity=Success
Facility=ITF
SymbolicName=PH_S_STOP_GRAPH_SOLVING
Language=English
Stop graph solving.
.

MessageId=0x005
Severity=Success
Facility=ITF
SymbolicName=PH_S_GRAPH_VERIFICATION_SKIPPED
Language=English
Graph verification skipped.
.

MessageId=0x006
Severity=Success
Facility=ITF
SymbolicName=PH_S_GRAPH_SOLVING_STOPPED
Language=English
Graph solving has been stopped.
.

MessageId=0x007
Severity=Success
Facility=ITF
SymbolicName=PH_S_TABLE_RESIZE_IMMINENT
Language=English
Table resize imminent.
.

MessageId=0x008
Severity=Success
Facility=ITF
SymbolicName=PH_S_USE_NEW_GRAPH_FOR_SOLVING
Language=English
Use new graph for solving.
.

MessageId=0x009
Severity=Success
Facility=ITF
SymbolicName=PH_S_NO_KEY_SIZE_EXTRACTED_FROM_FILENAME
Language=English
No key size extracted from file name.
.

MessageId=0x00a
Severity=Success
Facility=ITF
SymbolicName=PH_S_MAX_ATTEMPTS_REACHED
Language=English
Maximum attempts at solving reached.
.

MessageId=0x00b
Severity=Success
Facility=ITF
SymbolicName=PH_S_FIXED_ATTEMPTS_REACHED
Language=English
Fixed attempts at solving reached.
.

MessageId=0x00c
Severity=Success
Facility=ITF
SymbolicName=PH_S_FUNCTION_HOOK_CALLBACK_DLL_INITIALIZED
Language=English
Function hook callback DLL initialized.
.

MessageId=0x00d
Severity=Success
Facility=ITF
SymbolicName=PH_S_TABLE_CREATE_PARAMETER_NOT_FOUND
Language=English
No table create parameter could be found for the given Id.
.

MessageId=0x00e
Severity=Fail
Facility=ITF
SymbolicName=PH_S_CU_KERNEL_RUNTIME_TARGET_REACHED
Language=English
CUDA kernel runtime target reached.
.

;
;////////////////////////////////////////////////////////////////////////////////
;// PH_SEVERITY_INFORMATIONAL
;////////////////////////////////////////////////////////////////////////////////
;

MessageId=0x080
Severity=Informational
Facility=ITF
SymbolicName=PH_I_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT
Language=English
Create table routine received shutdown event.
.

MessageId=0x081
Severity=Informational
Facility=ITF
SymbolicName=PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION
Language=English
Create table routine failed to find perfect hash solution.
.

MessageId=0x082
Severity=Informational
Facility=ITF
SymbolicName=PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED
Language=English
The maximum number of table resize events was reached before a perfect hash table solution could be found.
.

MessageId=0x083
Severity=Informational
Facility=ITF
SymbolicName=PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE
Language=English
The requested number of table elements was too large.
.

MessageId=0x084
Severity=Informational
Facility=ITF
SymbolicName=PH_I_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS
Language=English
Failed to allocate memory for all graphs.
.

MessageId=0x085
Severity=Informational
Facility=ITF
SymbolicName=PH_I_LOW_MEMORY
Language=English
The system is running low on free memory.
.

MessageId=0x086
Severity=Informational
Facility=ITF
SymbolicName=PH_I_OUT_OF_MEMORY
Language=English
The system is out of memory.
.

MessageId=0x087
Severity=Informational
Facility=ITF
SymbolicName=PH_I_TABLE_CREATED_BUT_VALUES_ARRAY_ALLOC_FAILED
Language=English
The table was created successfully, however, the values array could not be allocated.  The table cannot be used.
.

MessageId=0x088
Severity=Informational
Facility=ITF
SymbolicName=PH_I_SOLVE_TIMEOUT_EXPIRED
Language=English
Solve timeout expired.
.

MessageId=0x089
SymbolicName=PH_I_CUDA_OUT_OF_MEMORY
Language=English
The CUDA device is out of memory.
.


;
;////////////////////////////////////////////////////////////////////////////////
;// PH_SEVERITY_INFORMATIONAL -- Usage Messages
;////////////////////////////////////////////////////////////////////////////////
;

MessageId=0x100
Severity=Informational
Facility=ITF
SymbolicName=PH_MSG_PERFECT_HASH_ALGO_HASH_MASK_NAMES
Language=English
Algorithms:

   ID | Name
    1   Chm01

All Hash Functions:

   ID | Name (Number of Seeds)
    1   MultiplyShiftR (3)
    2   MultiplyShiftRX (3)
    3   Mulshrolate2RX (3)
    4   Mulshrolate4RX (5)
    5   XorShiftMultiplyRX (3)
    6   MultiplyXorShiftMultiplyRX (5)

Mask Functions:

  ID | Name
   2   And

.

MessageId=0x101
Severity=Informational
Facility=ITF
SymbolicName=PH_MSG_PERFECT_HASH_USAGE
Language=English

PerfectHashBulkCreate.exe Usage:
    <KeysDirectory> <OutputDirectory>
    <Algorithm> <HashFunction> <MaskFunction>
    <MaximumConcurrency>
    [BulkCreateFlags] [KeysLoadFlags] [TableCreateFlags]
    [TableCompileFlags] [TableCreateParameters]

PerfectHashCreate.exe Usage:
    <KeysPath> <OutputDirectory>
    <Algorithm> <HashFunction> <MaskFunction>
    <MaximumConcurrency>
    [CreateFlags] [KeysLoadFlags] [TableCreateFlags]
    [TableCompileFlags] [TableCreateParameters]

Keep the saved command on one line. The limit is 32,766 UTF-16 code units
on Windows or 32,766 bytes on POSIX, including the program name.
On POSIX, each option is limited to 16,382 bytes including its name and
leading dashes. Input and output paths are also subject to system limits.

Create and Bulk Create Flags:

    --SkipTestAfterCreate

        Normally, after a table has been successfully created, it is tested.
        Setting this flag disables this behavior.

        N.B. This will also disable benchmarking, so no performance information
             will be present in the .csv output file.

    --Compile

        Compiles the table after creation.

        N.B. msbuild.exe must be on the PATH environment variable for this
             to work.  (The current error message if this isn't the case is
             quite cryptic.)

Input keys:

    PerfectHashCreate accepts .keys binary files or .txt text files. For
    .txt (case insensitive), write one unsigned decimal or 0x-prefixed
    hexadecimal value per line. Leading zeroes are decimal. A UTF-8 BOM,
    LF or CRLF, spaces, tabs, blank lines and # or // comments are allowed.
    Text keys are sorted on load. Duplicates and overflow are errors.

    --TextKeys

        PerfectHashBulkCreate scans only .keys files by default. Use
        --TextKeys to scan only .txt files, even in a mixed directory.

    --KeySizeInBytes=<1|2|4|8>

        Binary inputs default to 4 bytes per key. Text inputs default to 4
        bytes or 8 if any value exceeds 4294967295. An explicit width limits
        every input value to that unsigned range. Chm01 handles 1- and
        2-byte keys using a 32-bit graph key.

Keys Load Flags:

    --TryLargePagesForKeysData

        Tries to allocate the keys buffer using large pages.

    --SkipKeysVerification

        Skips checking key order and building the keys bitmap. For binary
        files, the loader still scans for zero and may read every key.
        For 8-byte binary keys, this flag also skips projection, so
        Chm01 requires MultiplyShiftR or MultiplyShiftRX.
        Text keys are always sorted and checked for duplicates.

    --DisableImplicitKeyDownsizing

        By default, the loader compresses 64-bit keys when it can select
        at most 32 bits that distinguish every key. It keeps an existing
        OR mask that fits. Otherwise it drops constant bits and can keep
        the highest differing bits of sorted neighbors. Extra bits may
        join adjacent runs or keep a nonzero key from becoming zero.
        The loader allocates a new array for the extracted 32-bit keys.
        A newly introduced zero can require a bipartite CHM graph.
        Specify this flag to keep the original 64-bit keys. Native 64-bit
        Chm01 C output supports MultiplyShiftR and MultiplyShiftRX.

    --TryInferKeySizeFromKeysFilename

        For binary files, use the final number in the base name as a bit
        width if it is 8, 16, 32 or 64 (e.g. foo64.keys). Other numbers
        such as the count in Keys-31016.keys select the 32-bit default.
        This flag overrides --KeySizeInBytes for binary inputs only.

Table Create Flags:

    --Silent

        Disables console printing of the dots, dashes and other characters used
        to (crudely) visualize the result of individual table create operations,
        and disable best graph information from being printed to the console.

        N.B. Implies --Quiet.

    --Quiet

        Disables printing best graph information to the console; only the dots
        and dashes etc. will be printed.

        N.B. Incompatible with --Silent.

    --BinaryOnly

        Writes the .pht1 table and its :Info metadata stream without
        generating source or build files. Keep both files together on
        systems that store :Info as a separate file. CSV output, the
        table-size cache and the post-create test are unchanged.
        The pair is written in a temporary directory. After a successful
        solve, any existing destination directory moves to old, including
        unrelated files. This applies even without a resize. Use a fresh
        output directory to avoid accumulating old results. Use one writer
        per destination. If publication fails, check old and PhStage_*
        for the previous and new output.

        Incompatible with --NoFileIo and with --Compile without JIT.

    --NoFileIo

        Skips table and source file generation. Leaves the keys file and
        its .TableSize cache unchanged. With --UsePreviousTableSize, reads
        the cache if present. To also suppress CSV output in the output
        directory, specify --DisableCsvOutputFile.

    --Paranoid

        Enables redundant checks in the routine that determines whether or not
        a generated graph is acyclic.

    --FirstGraphWins | --FindBestGraph

        --FirstGraphWins [default]

            This is the default behavior.  When searching for solutions in
            parallel, the first graph to be found, "wins".  i.e. it's the
            solution that is subsequently written to disk.

        --FindBestGraph

            Requires the following two table create parameters to be present:

                --BestCoverageAttempts=N
                --BestCoverageType=<CoverageType>

            The table create routine will then run until it finds the number of
            best coverage attempts specified.  At that point, the graph that was
            found to be the "best" based on the coverage type predicate "wins",
            and is subsequently saved to disk.

            N.B. This option is significantly more CPU intensive than the
                 --FirstGraphWins mode, however, it is highly probable that it
                 will find a graph that is better (based on the predicate) than
                 when in first graph wins mode.

        N.B. See also: --TargetNumberOfSolutions, --FixedAttempts.

    --TuneBestGraph

        Enable --FindBestGraph on Chm01 and time distinct finalists on
        this CPU before saving the table. Incompatible with an explicit
        --FirstGraphWins. The default primary rule is
        LowestWindowedEndpointCacheLines. Without a search budget,
        --TuneBestGraph uses --MaxAttempts=256. Its default minimum
        key count is 1.

        The tuner requires 32-bit solver keys, so it accepts 64-bit
        inputs only after downsizing.

        A challenger must win both pairs of trials and reduce median
        lookup time by at least 1.5 percent. Timing can change the winner
        between runs. A single finalist skips timing.

    --UseKeyDeltaPreFilter

        With --FindBestGraph on sorted 32-bit keys, use the most frequent
        adjacent key differences to screen MultiplyShiftR or MultiplyShiftRX
        multipliers after finding a first winner. Applies to Chm01 searches
        for LowestWindowedEndpointCacheLines or LowestWindowedEndpointPages.
        This heuristic can skip good candidates. It is off by default.

    --SkipMemoryCoverageInFirstGraphWinsMode

        Skips calculating memory coverage information when in "first graph wins"
        mode.  This will result in the corresponding fields in the .csv output
        indicating 0.

    --SkipGraphVerification

        When present, skips the internal graph verification check that ensures
        a valid perfect hash solution has been found (i.e. with no collisions
        across the entire key set).

    --DisableCsvOutputFile

        When present, disables writing the .csv output file.  This is required
        when running multiple instances of the tool against the same output
        directory in parallel.

    --OmitCsvRowIfTableCreateFailed

        When present, omits writing a row in the .csv output file if table
        creation fails for a given keys file.  Ignored if --DisableCsvOutputFile
        is speficied.

    --OmitCsvRowIfTableCreateSucceeded

        When present, omits writing a row in the .csv output file if table
        creation succeeded for a given keys file.  Ignored if
        --DisableCsvOutputFile is specified.

    --IndexOnly

        Use this flag when your application manages its own values.
        The generated C library defines CPH_INDEX_ONLY and omits the
        values array and routines such as Insert(), Lookup() and Delete().
        The build includes Test and BenchmarkIndex and omits BenchmarkFull.

        Test checks Index() for every input key. When the library includes
        the keys, Test also checks IndexBsearch(), which returns the exact
        index of a matching key or (CPHINDEX)-1 on a miss.

    --UseRwsSectionForTableValues [default]
    --DoNotUseRwsSectionForTableValues

        When set, tells the linker to use a shared read-write section for the
        table values array, e.g.: #pragma comment(linker,"/section:.cphval,rws")
        This will result in the table values array being accessible across
        multiple processes.  Thus, the array will persist as long as one process
        maintains an open section (mapping); i.e. keeps the .dll loaded.

    --UseNonTemporalAvx2Routines

        When set, uses implementations of RtlCopyPages and RtlFillPages that
        use non-temporal hints.

    --ClampNumberOfEdges

        When resizing a power-of-two table, keep the edge count at the
        number of keys rounded up to a power of two.  By default, the edge
        count grows to half the new vertex count.  FastRange ignores this
        flag and uses one edge per key.

    --UseBipartiteGraph | --Bipartite

        Partitions the CHM01 2-graph into two disjoint vertex halves
        (v1 in [0, m/2), v2 in [m/2, m)), eliminating self-loops (v1 == v2)
        and odd cycles while supporting literal key 0 across all curated
        multiplicative/rotational hash functions with zero extra lookup
        instructions.

    --UseFastRange | --FastRange

        Uses Lemire FastRange32 non-power-of-two bipartite vertex mapping
        (~2.10n smooth table sizing) with modular uint16/uint32 direct sum
        assignment, eliminating the 4x power-of-two memory cliff at n = 2^k + 1
        and extending 16-bit Assigned16 tables up to n = 65,536 keys.  Implies
        bipartite vertex partitioning.

    --FastRangeBank1Ratio=<ratio> | --FastRangeBank1Elements=<count>
    --FastRangeBank2Ratio=<ratio> | --FastRangeBank2Elements=<count>

        Size each bank by a positive multiple of the key count or a positive
        element count. Omit one bank to derive it for a ratio product of at
        least 1.10. The total after alignment and initial growth must exceed
        the key count. Both banks grow by about 25 percent on resize and
        round up to whole cache lines.

    --FastRangeAsymmetryPreset=None|Auto|L1|L2|L3

        Select a preset instead of explicit bank sizes. Auto targets a 24 KiB
        first bank for small tables, 512 KiB for medium tables or a 0.44/2.50
        split for large tables. On 4 KiB pages the second bank stays within
        8 MiB initially if a symmetric bank would fit. None is the default.

    --UseCacheSkew | --DisableCacheSkew

        Explicit bank sizes and active presets enable FastRange and cache
        skew by default. Above 32 KiB in the first bank, skew places the
        second bank at byte offset 2112 modulo 4096. Plain --UseFastRange
        keeps its symmetric dimensions unless skew is requested. Use only
        one skew flag. C, C++, Rust, CUDA, Python, SystemVerilog and
        RawDog JIT support unequal banks.

        Explicit sizes, active presets and skew bypass the single-count
        size cache. CUDA attempt shards use the 4 KiB preset limits so
        each worker searches the same graph dimensions.

    --DisableOddSeeds | --UseRawSeeds

        By default, 32-bit multiplicative seed draws are forced odd (seed |= 1,
        with Classic even-attempt singly-even alternation on MultiplyShiftRX
        and equal-5-bit-count MultiplyShiftR/Mulshrolate2RX to avoid guaranteed
        odd-multiplier 0x80000000 fixed-point self-loops whenever its
        shifted/rotated bit remains nonzero) and shift/rotate seed bytes are
        normalized into valid ranges (1..31 for rotational/xorshift hashes and
        FastRange MultiplyShiftR; 0..HashShift for power-of-two
        MultiplyShiftR), falling back to raw RNG draws every 4th attempt after
        64 attempts.  Explicit --Seeds and --Seed3Byte*MaskCounts values take
        precedence after normalization.  Specifying this flag reverts all
        attempts to raw RNG seed draws for A/B comparison (non-FastRange RX
        Seed3.Byte1 remains clamped to [HashShift, 31] for memory safety).

    --UseOriginalSeededHashRoutines

        When set, uses the original (slower) seeded hash routines (the ones
        that return an HRESULT return code and write the hash value to an
        output parameter) -- as opposed to using the newer, faster, "Ex"
        version of the hash routines.

        N.B. This flag is incompatible with --HashAllKeysFirst.

    --HashAllKeysFirst [default]
    --DoNotHashAllKeysFirst

        When set, changes the graph solving logic such that vertices (i.e.
        hash values) are generated for all keys up-front, prior to graph
        construction.  The hashed keys are stored in a "vertex pair" array.
        The page table type and page protection applied to this array can be
        further refined by the following flags.

        N.B. This flag is incompatible with --UseOriginalSeededHashRoutines.

    --EnableWriteCombineForVertexPairs

        When set, allocates the memory for the vertex pairs array with
        write-combine page protection.

        N.B. Only applies when --HashAllKeysFirst is set.  Incompatible with
             --TryLargePagesForVertexPairs.

    --RemoveWriteCombineAfterSuccessfulHashKeys

        When set, automatically changes the page protection of the vertex
        pairs array (after successful hashing of all keys without any vertex
        collisions) from PAGE_READWRITE|PAGE_WRITECOMBINE to PAGE_READONLY.

        N.B. Only applies when the flags --EnableWriteCombineForVertexPairs
             and --HashAllKeysFirst is set.

    --TryLargePagesForVertexPairs

        When set, tries to allocate the array for vertex pairs using large
        pages.

        N.B. Only applies when HashAllKeysFirst is set.  Incompatible with
             EnableWriteCombineForVertexPairs.

    --TryLargePagesForGraphEdgeAndVertexArrays

        When set, tries to allocate the edge and vertex arrays used by graphs
        during solving using large pages.

    --TryLargePagesForGraphTableData

        When set, tries to allocate the table data used by graphs during
        solving using large pages.

    --UsePreviousTableSize

        When set, uses any previously-recorded table sizes associated with
        the keys file for the given algorithm, hash function and masking type.

        N.B. To forcibly delete all previously-recorded table sizes from all
             keys in a directory, the following PowerShell snippet can be used:

             PS C:\Temp\keys> Get-Item -Path *.keys -Stream *.TableSize | Remove-Item

    --IncludeNumberOfTableResizeEventsInOutputPath

        When set, incorporates the number of table resize events encountered
        whilst searching for a perfect hash solution into the final output
        names, e.g.:

            C:\Temp\output\KernelBase_2485_1_Chm01_MultiplyShiftR_And\...
                                           ^
                                           Number of resize events.

    --IncludeNumberOfTableElementsInOutputPath

        When set, incorporates the number of table elements (i.e. the final
        table size) into the output path, e.g.:

            C:\Temp\output\KernelBase_2485_16384_Chm01_MultiplyShiftR_And\...
                                           ^
                                           Number of table elements.

        N.B. These two flags can be combined, yielding a path as follows:

            C:\Temp\output\KernelBase_2485_1_16384_Chm01_MultiplyShiftR_And\...

        N.B. It is important to understand how table resize events impact the
             behavior of this program if one or both of these flags are present.
             Using the example above, the initial path that will be used for
             the solution will be:

                C:\Temp\output\KernelBase_2485_0_8192_Chm01_MultiplyShiftR_And\...

             After the maximum number of attempts are reached, a table resize
             event occurs; the new path component will be:

                C:\Temp\output\KernelBase_2485_1_16384_Chm01_MultiplyShiftR_And\...

             However, the actual renaming of the directory is not done until
             a solution has been found and all files have been written.  If
             this program is being run repeatedly, then the target directory
             will already exist.  This complicates things, as, unlike files,
             we can't just replace an existing directory with a new one.

             There are two ways this could be handled: a) delete all the
             existing files under the target path, then delete the directory,
             then perform the rename, or b) move the target directory somewhere
             else first, preserving the existing contents, then proceed with
             the rename.

             This program takes the latter approach.  The existing directory
             will be moved to:

                C:\Temp\output\old\KernelBase_1_16384_Chm01_MultiplyShiftR_And_2018-11-19-011023-512\...

             Windows appends the existing directory's creation time.
             POSIX appends the current UTC time. Both shorten long archive
             names and try a numeric suffix if a name is already in use.

             The point of mentioning all of this is the following: when one or
             both of these flags are routinely specified, the number of output
             files rooted in the output directory's 'old' subdirectory will grow
             rapidly, consuming a lot of disk space.  Thus, if the old files are
             not required, it is recommended to regularly delete them manually.

    --RngUseRandomStartSeed

        Used in conjunction with --Rng.  If present, initializes the random
        number generator with a random seed (obtained via the operating system).
        If not present, the default seed 0x2019090319811025 will be used.

        N.B. If you're benchmarking performance, omit this flag, as starting
             from the same default seed is required to get comparable runs.

        See Also:

            --Rng
            --RngSeed
            --RngSubsequence
            --RngOffset

    --TryUseAvx2HashFunction [default]
    --DoNotTryUseAvx2HashFunction

        When set, tries to use optimized AVX2 routines for hashing keys, if
        applicable.

        N.B. Only applies when HashAllKeysFirst is set.

    --TryUseAvx512HashFunction

        When set, tries to use optimized AVX512 routines for hashing keys, if
        applicable.

        N.B. Only applies when HashAllKeysFirst is set.

    --TryUseJitHashFunction

        When set, tries to hash keys with routines compiled for the table by
        the LLVM JIT.  Applies to Chm01 with 32-bit keys, the And mask function,
        and all curated hash functions (MultiplyShiftR, MultiplyShiftRX,
        Mulshrolate2RX, Mulshrolate4RX, XorShiftMultiplyRX, and
        MultiplyXorShiftMultiplyRX).  When the JIT routines are available,
        they take precedence over the AVX2, AVX512 and NEON routines; when
        they are not (for example, if LLVM support is absent), solving
        continues with those routines.  The UsedJitHashFunction column of the
        .csv output file reports whether the JIT routines were used.

        N.B. Only applies when HashAllKeysFirst is set.

    --DoNotTryUseNeonHashFunction

        Disables ARM64 NEON key hashing for MultiplyShiftR, MultiplyShiftRX,
        Mulshrolate2RX, Mulshrolate4RX, XorShiftMultiplyRX, and
        MultiplyXorShiftMultiplyRX when HashAllKeysFirst is set.  Both 16-bit
        and 32-bit vertices support NEON.  A selected hash JIT takes precedence.

    --DoNotTryUseAvx2MemoryCoverageFunction

        When set, disables automatically using the AVX2 memory coverage
        calculation routine when the CPU supports the AVX2 instruction set.

    --IncludeKeysInCompiledDll [default]
    --DoNotIncludeKeysInCompiledDll

        By default, the CLI includes the keys in the compiled library
        to support IndexBsearch(). Use --DoNotIncludeKeysInCompiledDll
        to omit both the keys and IndexBsearch() from the library.
        Test and BenchmarkIndex still use the generated _Keys.c file.

        The standalone _Unity.c source contains the keys even with this
        flag or --IndexOnly. Define CPH_OMIT_KEYS to exclude them from the
        build. Remove the key array before sharing private input.

    --DisableSavingCallbackTableValues

        When set, does not attempt to save the runtime table values when running
        with a _penter-hooked binary.

    --DoNotTryUseHash16Impl

        By default, if the following conditions exist, the library will
        automatically switch to using the USHORT, 16-bit implementations
        of hash functions and assigned table data seamlessly during graph
        solving:

            - Algorithm is Chm01.
            - GraphImpl is 3.
            - Number of vertices is <= 65,534 (i.e. MAX_USHORT-1).

        This provides significant performance improvements, which is why it's
        the default.  To disable this behavior, set this flag.  This flag is
        intended to be used during debugging and performance comparisons when
        benchmarking -- you shouldn't need to use it in normal use.

        N.B. This only affects the solving graph and table instances; the
             compiled perfect hash table generated files will still use the
             appropriate USHORT C-types if applicable (number of vertices less
             than or equal to 65,534).

.

;//
;// We have to split the usage up to avoid exceeding the maximum message
;// length of 65,534.
;//

MessageId=0x106
Severity=Informational
Facility=ITF
SymbolicName=PH_MSG_PERFECT_HASH_USAGE_CONTINUED_1
Language=English
Table Compile Flags:

    --Jit

        Compiles an in-memory, online JIT representation of the table using
        LLVM.

    --JitIndex64

        Also compiles the Index64() routine (keys must have been
        downsized from 64-bit to 32-bit for this to be valid).

    --JitIndex32x2
    --JitIndex32x4
    --JitIndex32x8
    --JitIndex32x16

        Compiles the 2-wide, 4-wide, 8-wide, or 16-wide Index32() routines.
        On x86-64 the x16 variant requires AVX-512 support from the JIT
        backend; on ARM64 it requires only NEON.

    --JitVectorIndex32x2
    --JitVectorIndex32x4
    --JitVectorIndex32x8

        Compiles vectorized 2-wide, 4-wide, or 8-wide Index32() routines.
        These imply --JitIndex32x2/--JitIndex32x4 and are intended to map
        to NEON/SVE/SSE on the active CPU architecture. The 8-wide variant
        follows the same behavior.

    --JitMaxIsa=Auto|Avx|Avx2|Avx512|Neon|Sve|Sve2

        Caps the maximum ISA used by the LLVM JIT backend. Auto selects the
        host CPU features. Avx/Avx2/Avx512 downgrade the maximum ISA even if
        the host CPU supports higher levels. Neon/Sve/Sve2 apply to AArch64.

Table Create Parameters:

    --GraphImpl=1|2|3 [default: 3]

        Selects the backend version of the graph assignment step.  Version 1
        matches the original CHM algorithm, version 2 is faster and was derived
        from NetBSD's nbperf module, version 3 is even faster and was derived
        from additional improvements to NetBSD's nbperf module in 2020.

    --ValueSizeInBytes=4|8

        Sets the size, in bytes, of the value element that will be stored in the
        compiled perfect hash table via Insert().  Defaults to 4 bytes (ULONG).

    --MainWorkThreadpoolPriority=<High|Normal|Low> [default: Normal]
    --FileWorkThreadpoolPriority=<High|Normal|Low> [default: Normal]

        Sets the main work (i.e. the CPU-intensive graph solving) threadpool
        priority, or the file work threadpool priority, to the given value.

    --AttemptsBeforeTableResize=N

        Sets the number of solve attempts before a permitted resize.
        The default is 4,294,967,295. If you omit --MinAttempts,
        --MaxAttempts and --FixedAttempts, either condition below
        lowers the default to 4,096.

            - The graph uses bipartite or FastRange mapping and
              best-graph search is inactive.

            - A curated hash uses a nonzero --Seeds override or
              weighted --Seed3Byte*MaskCounts for a byte it reads.
              With or without best-graph search, this applies to
              all text files and to binary files with --SkipKeysVerification.
              For verified binary files, it covers 1- or 2-byte keys
              and native 64-bit keys. It also covers 64-bit keys
              projected to 32 bits if no original key is zero and the
              bitwise OR of the original keys has more than 32 bits set.

        For those seed overrides, --FindBestGraph limits attempts at
        the size that produced a solution. The default budget, including
        attempts before the first win at that size, is the larger of
        4,096 and the resize threshold. A positive --FixedAttempts,
        --MaxAttempts, --MaxNumberOfEqualBestGraphs or
        --MaxSolveTimeInSeconds replaces this default.

        For Chm02, zero disables resizing. In the seed override cases
        above, zero requires an attempt limit or --MaxSolveTimeInSeconds
        greater than zero so the search can stop before its first win.

    --MaxNumberOfTableResizes=N [default = 5]

        Maximum number of table resizes that will be permitted before giving up.

    --InitialNumberOfTableResizes=N [default = 0]

        Initial number of table resizes to simulate before attempting graph
        solving.  Each table resize doubles the number of vertices used to
        solve the graph, which lowers the keys-to-vertices ratio, which will
        improve graph solving probability.

    --AutoResizeWhenKeysToEdgesRatioExceeds=D

        Supplies a keys to edges ratio that, if exceeded, results in an auto
        resize, i.e. the equivalent of --InitialNumberOfTableResizes=1.  Valid
        values are above 0.0 and less than 1.0.  Typical values would be 0.8 to
        0.9 depending on the hash function being used.

        This will result in much faster solving rates for "nearly full" key sets
        (i.e., when the number of keys is very close to a power of two, e.g.
         HydrogenWorld-31016.keys).

    --BestCoverageAttempts=N

        Where N is a positive integer, and represents the number of attempts
        that will be made at finding a "best" graph (based on the best coverage
        type requested below) before the create table routine returns.  For
        example, if this value is set to 5, the solving will stop when the 5th
        new best graph is found.  (A graph is considered a "new best" if its
        coverage type predicate (below) is the highest/lowest seen before; see
        also, --MaxNumberOfEqualBestGraphs.)

    --BestCoverageType=<CoverageType>

        Indicates the predicate to determine what constitutes the best graph.

        N.B. The terms "best graph" and "best coverage" mean the same thing.
             You're either in "first graph wins" mode, or "find best graph"
             mode.  When the latter applies, we're looking for the best graph,
             and that means the one with the winning coverage predicate.

        Valid coverage types:

            HighestNumberOfEmptyPages
            LowestNumberOfEmptyPages

            HighestNumberOfEmptyLargePages
            LowestNumberOfEmptyLargePages

            HighestNumberOfEmptyCacheLines
            LowestNumberOfEmptyCacheLines

            HighestNumberOfEmptyGpuSectors
            LowestNumberOfEmptyGpuSectors

            HighestNumberOfEmptyGpuCacheLines
            LowestNumberOfEmptyGpuCacheLines

            HighestNumberOfUsedPages
            LowestNumberOfUsedPages

            HighestNumberOfUsedLargePages
            LowestNumberOfUsedLargePages

            HighestNumberOfUsedCacheLines
            LowestNumberOfUsedCacheLines

            HighestNumberOfUsedGpuSectors
            LowestNumberOfUsedGpuSectors

            HighestNumberOfUsedGpuCacheLines
            LowestNumberOfUsedGpuCacheLines

            HighestMaxGraphTraversalDepth
            LowestMaxGraphTraversalDepth

            HighestTotalGraphTraversals
            LowestTotalGraphTraversals

            HighestNumberOfEmptyVertices
            LowestNumberOfEmptyVertices

            HighestNumberOfCollisionsDuringAssignment
            LowestNumberOfCollisionsDuringAssignment

            HighestMaxAssignedPerCacheLineCount
            LowestMaxAssignedPerCacheLineCount

            HighestMaxAssignedPerGpuSectorCount
            LowestMaxAssignedPerGpuSectorCount

            HighestMaxAssignedPerGpuCacheLineCount
            LowestMaxAssignedPerGpuCacheLineCount

            HighestPredictedNumberOfFilledCacheLines
            LowestPredictedNumberOfFilledCacheLines

            HighestSlope
            LowestSlope

            HighestScore
            LowestScore

            HighestRank
            LowestRank

            HighestGpuSectorScore
            LowestGpuSectorScore

            HighestGpuSectorRank
            LowestGpuSectorRank

        The following Chm01 predicates score both endpoint reads for each
        key in --KeysSubset, or all keys if omitted. GraphImpl 1 and 2
        require --HashAllKeysFirst.

            LowestNumberOfEndpointUsedCacheLines
            HighestNumberOfEndpointUsedCacheLines

            HighestNumberOfEndpointEmptyCacheLines
            LowestNumberOfEndpointEmptyCacheLines

            HighestNumberOfKeysWithVerticesMappingToSameCacheLine
            LowestNumberOfKeysWithVerticesMappingToSameCacheLine

            LowestWindowedEndpointCacheLines
            HighestWindowedEndpointCacheLines

            HighestHardwareLocalityScore
            LowestHardwareLocalityScore

            LowestWindowedEndpointPages
            HighestWindowedEndpointPages

            HighestEndpointReadConcentration
            LowestEndpointReadConcentration

            LowestSimulatedDtlbMisses
            HighestSimulatedDtlbMisses

        WindowedEndpointPages counts mean distinct table pages per
        half-overlapping window of up to 256 keys. EndpointReadConcentration
        sums squared read counts per 64-byte line. SimulatedDtlbMisses
        counts page misses in a fully associative LRU model on a second
        pass after warmup. The two page-based predicates use the effective
        table page size. Their Lowest variants break ties by preferring
        fewer distinct cache lines per window.

        The following predicates must be used in conjunction with --KeysSubset
        (only applies to PerfectHashCreate.exe):

            HighestMaxAssignedPerCacheLineCountForKeysSubset
            LowestMaxAssignedPerCacheLineCountForKeysSubset

            HighestMaxAssignedPerGpuSectorCountForKeysSubset
            LowestMaxAssignedPerGpuSectorCountForKeysSubset

            HighestMaxAssignedPerGpuCacheLineCountForKeysSubset
            LowestMaxAssignedPerGpuCacheLineCountForKeysSubset

            HighestNumberOfCacheLinesUsedByKeysSubset
            LowestNumberOfCacheLinesUsedByKeysSubset

            HighestNumberOfGpuSectorsUsedByKeysSubset
            LowestNumberOfGpuSectorsUsedByKeysSubset

            HighestNumberOfGpuCacheLinesUsedByKeysSubset
            LowestNumberOfGpuCacheLinesUsedByKeysSubset

            HighestNumberOfLargePagesUsedByKeysSubset
            LowestNumberOfLargePagesUsedByKeysSubset

            HighestNumberOfPagesUsedByKeysSubset
            LowestNumberOfPagesUsedByKeysSubset

    --TuneBestGraphOrder=Auto|Sorted|Random

        Requires --TuneBestGraph. Probe the supplied --KeysSubset or
        the input keys. Auto (default) uses the supplied subset order.
        Otherwise Auto uses sorted probes for explicit windowed or
        simulated TLB rules and random probes for HighestScore,
        HighestRank, HighestEndpointReadConcentration or
        LowestNumberOfEndpointUsedCacheLines. Other rules and an
        unspecified primary use equal parts sorted and random probes.

    --BestGraphShortlistCount=3|5

        Requires --TuneBestGraph. The default three rules minimize
        windowed cache lines, maximize endpoint read concentration and
        minimize windowed pages. Five adds the fewest used endpoint
        cache lines and the fewest simulated data TLB misses.

    --BestCoverageDtlbEntries=N

        Set the simulated data TLB capacity to 16 through 256 entries
        (default 64). When the table or maximum probe footprint fits,
        both miss objectives reach zero on the first solution. Use
        --FixedAttempts to continue comparing ties.

    --MaxNumberOfEqualBestGraphs=N

        Where N is a positive integer, and represents the number of times an
        "equal" best graph is encountered (based on the best coverage type)
        before stopping further solving attempts for this graph.  For example,
        let's say you're using --BestCoverageType=HighestNumberOfEmptyCacheLines
        --BestCoverageAttempts=5, and that 4th new best graph encountered had a
        value of 8 for this coverage type; subsequent graphs that also have a
        value of 8 get classed as an "equal" best graph (as we've already found
        one with 8).  If we supply --MaxNumberOfEqualBestGraphs=10, then we'll
        stop further solving attempts once we see the 10th graph that has 8
        empty cache lines.

        This parameter is particularly useful for the "highest" predicates that
        aren't restricted by page or cache line quantities, e.g.:

            HighestMaxGraphTraversalDepth
            HighestTotalGraphTraversals
            HighestNumberOfCollisionsDuringAssignment

        However, it's still useful for all other predicates as a mechanism for
        avoiding never solving a graph (because you never hit the Nth best graph
        attempt).

    --MinNumberOfKeysForFindBestGraph=N [default: 512]

        Where N is a positive integer, and represents the minimum number of keys
        that need to be present before --FindBestGraph mode is honored (with the
        default being 512).  (There's very little to no benefit in performing
        extensive best graph searches for such small key sets, as there's not
        going to be enough variation in assigned value cache line occupancy to
        yield runtime performance differences.)

    --BestCoverageTargetValue=N

        Where N is a floating point number if the best coverage type uses
        doubles (i.e., HighestRank, LowestSlope), otherwise, a positive integer.

        When provided, graph solving will be stopped if a best graph's coverage
        value meets the target value provided by this parameter.  The type of
        comparison is derived from the coverage type, e.g., if the following
        params are provided:

            --BestCoverageType=HighestRank --BestCoverageTargetValue=0.5

        Then graph solving will stop when a solution is found that has a rank
        greater than or equal to 0.5.  If LowestRank was specified, the reverse
        applies: we'd stop solving as soon as we see a solution with a rank
        less than or equal to 0.5.

        In bulk create mode, the most useful predicate is rank, as it is a
        normalized score between [0.0, 1.0), and a rank of 0.5 or greater is
        usually indicative of a tightly-packed assigned table (which we want).
        Other predicates use absolute values, which aren't useful in bulk create
        context when you have many differing key sizes (e.g. HighestScore and
        --BestCoverageTargetValue=200000 does not make sense for bulk create as
        a table has to be a certain size in order to achieve that score).

        This parameter can be used in conjunction with other parameters like
        --FixedAttempts=N or --TargetNumberOfSolutions=N.  However, note that
        whichever limit is reached first will terminate the solving; i.e. if
        you use --BestCoverageType=HighestRank --BestCoverageTargetValue=0.5
        and --FixedAttempts=10, then solving will stop after 10 attempts,
        regardless of whether or not the target value is reached.

        Also note that this behavior, as with all "find best graph" behavior,
        is trumped by the logic that skips finding a best graph if there are
        less than the minimum number of keys available (default: 512).  This
        can be altered via --MinNumberOfKeysForFindBestGraph.

        In general, this parameter is useful for finding a balance between
        solving time and solution quality; some key sets may take a lot of
        attempts to break a rank of 0.39-0.40, but in general, most keys (at
        least in the venerable sys32 set) will eventually yield tables with
        a Rank of 0.5 or greater within a few seconds to a few minutes.

    --KeysSubset=N[,N+1,...] (e.g. --KeysSubset=10,50,123,600,670)

        Supply one or more distinct keys in ascending order. Endpoint
        predicates score these probes in order, including keys absent
        from the input. Construction still uses the entire key set.

        N.B. Only applies to PerfectHashCreate.exe.

    --TargetNumberOfSolutions=N

        Where N is a positive integer and represents a target number of
        solutions to find before stopping graph solving.  Typically only useful
        for benchmarking.

    --FixedAttempts=N

        Where N is a positive integer and represents a fixed number of attempts
        that will be made (irrespective of whether or not a solution was found)
        before graph solving stops.  Typically only useful for benchmarking.

    --Seeds=<n1,...n8>

        Supplies an optional comma-separated list of up to 8 integers that
        represent the seed values to use for every graph solving attempt.
        Each value may be zero, which tells the algorithm to use a random
        seed for this position as per normal.

        The logic is also cognizant of the hash function's seed masks, e.g.
        MultiplyShiftR has a seed mask of 0x1f1f for seed 3 (which is used to
        control the final right shift amount), so, if we use the following:

            --Seeds=0,0,0x1000

        It will use random bytes for the first two seeds.  For the second byte
        of the third seed, it'll use 0x10 (as 4096 is 0x1000), but will use a
        random byte for the first byte.  (If we were to use --Seeds=0,0,16,
        then the first byte will be locked to 0x10 and the second byte will
        be random.)

        This has proven useful for the hash function MultiplyShiftR when using
        --InitialNumberOfTableResizes=1 --Seeds=0,0,0x1010 as it forces all
        vertices to be constrained to the first half of the assigned array
        (thus negating the overhead of a table resize).  It may be useful in
        other contexts, too.

        N.B. Either hex or decimal can be used for the seed values.

    --Seed3Byte1MaskCounts=<n1,...n31>
    --Seed3Byte2MaskCounts=<n1,...n31>

        Supplies a comma-separated list of 32 integers that represent weighted
        counts of seed mask's byte values.  (Experimental.)

    --SolutionsFoundRatio=<double>
    --TryUsePredictedAttemptsToLimitMaxConcurrency

        Supplies a double (64-bit) floating point number indicating the ratio
        of solutions found (obtained from a prior run).  This is then used to
        calculate the predicted number of attempts required to solve a given
        graph; when combined with --TryUsePredictedAttemptsToLimitMaxConcurrency
        the maximum concurrency used when solving will be the minimum of the
        predicted attempts and the maximum concurrency indicated on the command
        line.

        N.B. These parameters are typically less useful for bulk-create options
             as each table will have different solving characteristics.

    --Rng=<RNG name>

        Supplies the name of a random number generator to use for obtaining the
        random bytes needed as part of graph solving.  Valid values:

            Philox43210

                Uses the Philox 4x32 10-round pseudo-RNG.  This is the default.
                This should be used when benchmarking creation performance, as
                it ensures the random numbers fed to each graph solving attempt
                are identical between runs, resulting in consistent runtimes
                across subsequent runs.  It may result in slower solving times
                versus the System RNG, depending on your key set.

            System

                Uses the standard operating system facilities for obtaining
                random data.  All other --Rng* parameters are ignored.  This
                should be used when attempting to find legitimate solutions,
                however, due to the inherent randomness, will result in varying
                runtimes across subsequent runs.

    --RngSeed=<Seed>

        Supplies a 64-bit seed used to initialize the RNG.  Defaults to
        0x2019090319811025, unless --RngUseRandomStartSeed is supplied (in which
        case, a random seed will be used, obtained via the operating system).

    --RngSubsequence=<Subsequence>

        Supplies the initial subsequence used by the RNG.  The first graph will
        use this sequence, with each additional graph adding 1 to this value for
        their subsequence.  This ensures parallel graphs generate different
        random numbers (even if the seed is identical) when solving.  (Defaults
        to 0.)

    --RngOffset=<Offset>

        Supplies the initial offset used by the RNG.  (Defaults to 0.)

    --Remark="Additional description about run"

        Adds a CSV remark. Commas and line breaks are rejected.

    --MaxSolveTimeInSeconds=<Seconds>

        Supplies the maximum number of seconds to try and solve an individual
        graph.

    --FunctionHookCallbackDllPath=<Path>

        Supplies a fully-qualified path to a .dll file that will be used as the
        callback handler for hooked functions.

    --FunctionHookCallbackFunctionName=<ExportedFunctionName>

        Supplies the exported function name to resolve from the callback module
        (above) and use as the callback for hooked functions.  The default is
        InterlockedIncrement.

    --FunctionHookCallbackIgnoreRip=<RelativeRIP>

        Supplies a relative RIP to ignore during function callback.  That is,
        if a caller matches the supplied relative RIP, the function callback
        will not be executed.

Console Output Character Legend

    N.B. You can limit console output to *just* the characters via the --Quiet
         command line parameter.  (--Silent will disable all console output.)

 Char | Meaning

    .   Table created successfully.

    +   Table resize event occured.

    x   Failed to create a table.  The maximum number of attempts at trying to
        solve the table at a given size was reached, and no more resize attempts
        were possible (due to the maximum resize limit also being hit).

    F   Failed to create a table due to a target not being reached by a specific
        number of attempts.

    *   None of the worker threads were able to allocate sufficient memory to
        attempt solving the graph.

    !   The system is out of memory.

    L   The system is running low on memory (a low memory event is triggered
        at about 90%% RAM usage).  In certain situations we can detect this
        situation prior to actually running out of memory; in these cases,
        we abort the current table creation attempt (which will instantly
        relieve system memory pressure).

    V   The graph was created successfully, however, we weren't able to allocate
        enough memory for the table values array in order for the array to be
        used after creation.  This can be avoided by supplying the command line
        parameter --SkipTestAfterCreate.

    T   The requested number of table elements was too large.

    S   A shutdown event was received.  This shouldn't be seen unless externally
        signaling the named shutdown event associated with a context.

    t   The solve timeout was reached before a solution was found.

    ?   The error code isn't recognized!  E-mail trent@trent.me with details.

.

MessageId=0x102
Severity=Informational
Facility=ITF
SymbolicName=PH_MSG_PERFECT_HASH_SELF_TEST_EXE_USAGE
Language=English
Usage: PerfectHashSelfTest.exe
    <TestDataDirectory> <OutputDirectory>
    <Algorithm> <HashFunction> <MaskFunction>
    <MaximumConcurrency>

N.B. This utility has been deprecated in favor of PerfectHashBulkCreate.exe.

.

;//
;// Disabled 31st Dec 2020: deprecated in favor of a single usage message
;// (PH_MSG_PERFECT_HASH_USAGE).
;//
;// MessageId=0x103
;// Severity=Informational
;// Facility=ITF
;// SymbolicName=PH_MSG_PERFECT_HASH_CREATE_EXE_USAGE
;// Language=English
;// Disabled.
;// .

MessageId=0x104
Severity=Informational
Facility=ITF
SymbolicName=PH_MSG_PERFECT_HASH_CONSOLE_KEYS_HELP
Language=English
[r] Refresh [f] Finish [e] Resize [c] Toggle Callback [?] More Help
.

MessageId=0x105
Severity=Informational
Facility=ITF
SymbolicName=PH_MSG_PERFECT_HASH_CONSOLE_KEYS_MORE_HELP
Language=English
[r] Refresh

    Press this at any time to refresh the current solving status for a given
    graph.

[f] Finish

    Finish solving the current table.  If in bulk create mode, this only applies
    to the active table; subsequent tables will still be processed.

    When in find best graph mode, It is safe to "finish" a table prior to it
    hitting the target coverage goal; i.e. the best graph solved at that time
    will be the winner for which all the usual post-processing (i.e. writing
    the output files, testing, etc.) will occur.

    If no solution has been found at all when finish is pressed, this is just
    treated as a failure to solve the table.  If in bulk create mode, the next
    table will be handled normally.

[e] Resize

    Force a table resize event.  This immediately stops graph solving and
    requests the next size up table (i.e. the next power of two up for the
    number of edges), then resumes solving with a new table size.  You can
    view the impact of resizes via the "Number of Table Resize Events:" in
    the console output.

[c] Toggle Callback

    If a hooked version of PerfectHash.dll is running, and a function hook
    callback DLL has been configured via --FunctionHookCallbackDllPath, this
    command allows you to quickly toggle the callback on and off and observe
    the immediate performance impact in the console via the "Current Attempts
    Per Second" metric.

    If function hooking is not active, this doesn't do anything.

.

;
;////////////////////////////////////////////////////////////////////////////////
;// PH_SEVERITY_FAIL
;////////////////////////////////////////////////////////////////////////////////
;

MessageId=0x201
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CREATE_TABLE_ALREADY_IN_PROGRESS
Language=English
A table creation operation is in progress for this context.
.

MessageId=0x202
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TOO_MANY_KEYS
Language=English
Too many keys.
.

MessageId=0x203
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INFO_FILE_SMALLER_THAN_HEADER
Language=English
:Info file is smaller than smallest known table header size.
.

MessageId=0x204
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_MAGIC_VALUES
Language=English
Invalid magic values.
.

MessageId=0x205
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_INFO_HEADER_SIZE
Language=English
Invalid :Info header size.
.

MessageId=0x206
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NUM_KEYS_MISMATCH_BETWEEN_HEADER_AND_KEYS
Language=English
The number of keys reported in the keys file does not match the number of keys reported in the header.
.

MessageId=0x207
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_ALGORITHM_ID
Language=English
Invalid algorithm ID.
.

MessageId=0x208
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_HASH_FUNCTION_ID
Language=English
Invalid hash function ID.
.

MessageId=0x209
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_MASK_FUNCTION_ID
Language=English
Invalid mask function ID.
.

MessageId=0x20a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_HEADER_KEY_SIZE_TOO_LARGE
Language=English
The key size reported by the header is too large.
.

MessageId=0x20b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NUM_KEYS_IS_ZERO
Language=English
The number of keys is zero.
.

MessageId=0x20c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NUM_TABLE_ELEMENTS_IS_ZERO
Language=English
The number of table elements is zero.
.

MessageId=0x20d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NUM_KEYS_EXCEEDS_NUM_TABLE_ELEMENTS
Language=English
The number of keys exceeds the number of table elements.
.

MessageId=0x20e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_EXPECTED_EOF_ACTUAL_EOF_MISMATCH
Language=English
The expected end of file does not match the actual end of file.
.

MessageId=0x20f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_FILE_SIZE_NOT_MULTIPLE_OF_KEY_SIZE
Language=English
The keys file size is not a multiple of the key size.
.

MessageId=0x210
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_NUM_SET_BITS_NUM_KEYS_MISMATCH
Language=English
The number of bits set for the keys bitmap does not match the number of keys.
.

MessageId=0x211
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DUPLICATE_KEYS_DETECTED
Language=English
Duplicate keys detected.  Key files must not contain duplicate keys.
.

;//
;// Disabled 21st Nov 2018: deprecated in favor of E_OUTOFMEMORY and PH_I_OUT_OF_MEMORY.
;// MessageId=0x212
;// Severity=Fail
;// Facility=ITF
;// SymbolicName=PH_E_HEAP_CREATE_FAILED
;// Language=English
;// A call to HeapCreate() failed.
;// .

MessageId=0x213
Severity=Fail
Facility=ITF
SymbolicName=PH_E_RTL_LOAD_SYMBOLS_FROM_MULTIPLE_MODULES_FAILED
Language=English
A call to RtlLoadSymbolsFromMultipleModules() failed.
.

MessageId=0x214
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_SELF_TEST_INVALID_NUM_ARGS
Language=English
Invalid number of arguments for context self-test.
.

MessageId=0x215
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_MAXIMUM_CONCURRENCY
Language=English
Invalid value for maximum concurrency.
.

MessageId=0x216
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SET_MAXIMUM_CONCURRENCY_FAILED
Language=English
Setting the maximum concurrency of the context failed.
.

MessageId=0x217
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INITIALIZE_LARGE_PAGES_FAILED
Language=English
Internal error when attempting to initialize large pages.
.

MessageId=0x218
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_NOT_SORTED
Language=English
The keys file supplied was not sorted.

Tip: Here's one way you can sort your keys in Python, assuming a filename of
     'mykeys.keys' and a key size of 32-bits:

import numpy as np
fp = np.memmap('mykeys.keys', dtype='uint32', mode='readwrite')
a = np.sort(np.unique(fp))
fp[:] = a[:]
del fp

.

MessageId=0x219
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_NOT_LOADED
Language=English
A keys file has not been loaded yet.
.

MessageId=0x21a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_LOAD_ALREADY_IN_PROGRESS
Language=English
A key loading operation is already in progress.
.

MessageId=0x21b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_ALREADY_LOADED
Language=English
A set of keys has already been loaded.
.

MessageId=0x21c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_KEYS_LOAD_FLAGS
Language=English
Invalid key load flags.
.

MessageId=0x21d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_KEY_SIZE
Language=English
Invalid key size.
.

MessageId=0x21e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_NOT_LOADED
Language=English
No table has been loaded yet.
.

MessageId=0x21f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_LOAD_ALREADY_IN_PROGRESS
Language=English
A table loading operation is already in progress.
.

;//
;// Removed 2018-10-01.
;//
;// MessageId=0x220
;// Severity=Fail
;// Facility=ITF
;// SymbolicName=PH_E_INVALID_CONTEXT_CREATE_TABLE_FLAGS
;// Language=English
;// Invalid context create table flags.
;// .
;//

MessageId=0x221
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CONTEXT_SELF_TEST_FLAGS
Language=English
Invalid context self-test flags.
.

MessageId=0x222
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TABLE_LOAD_FLAGS
Language=English
Invalid table load flags.
.

MessageId=0x223
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_LOCKED
Language=English
Table is locked.
.

MessageId=0x224
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SYSTEM_CALL_FAILED
Language=English
System call failed.
.

MessageId=0x225
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_ALREADY_CREATED
Language=English
The table instance has already been created.
.

MessageId=0x226
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_ALREADY_LOADED
Language=English
The table instance has already been loaded.
.

MessageId=0x227
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TABLE_COMPILE_FLAGS
Language=English
Invalid table compile flags.
.

MessageId=0x228
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_COMPILATION_NOT_AVAILABLE
Language=English
Table compilation is not available for the current combination of architecture, algorithm ID, hash function and masking type.
.

;//
;// Disabled 8th Nov 2018: changed to PH_I_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED
;// MessageId=0x229
;// Severity=Fail
;// Facility=ITF
;// SymbolicName=PH_E_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED
;// Language=English
;// The maximum number of table resize events was reached before a perfect hash table solution could be found.
;// .

;//
;// Disabled 8th Nov 2018: changed to PH_I_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE
;// MessageId=0x22a
;// Severity=Fail
;// Facility=ITF
;// SymbolicName=PH_E_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE
;// Language=English
;// The requested number of table elements was too large.
;// .

MessageId=0x22b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_TABLE_FILE
Language=English
Error preparing perfect hash table file.
.

MessageId=0x22c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_TABLE_FILE
Language=English
Error saving perfect hash table file.
.

;//
;// A perfect hash table solution was found, however, it did not
;// pass internal validation checks (e.g. collisions were found
;// when attempting to independently verify that the perfect hash
;// function generated no collisions).
;//

MessageId=0x22d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_VERIFICATION_FAILED
Language=English
Table verification failed.
.

MessageId=0x22e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_CROSS_COMPILATION_NOT_AVAILABLE
Language=English
Table cross-compilation is not available.
.

MessageId=0x22f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CPU_ARCH_ID
Language=English
The CPU architecture ID was invalid.
.

MessageId=0x230
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NOT_IMPLEMENTED
Language=English
Functionality not yet implemented.
.

MessageId=0x231
Severity=Fail
Facility=ITF
SymbolicName=PH_E_WORK_IN_PROGRESS
Language=English
Work in progress.
.

MessageId=0x232
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_FILE_BASENAME_NOT_VALID_C_IDENTIFIER
Language=English
Keys file base name is not a valid C identifier.
.

MessageId=0x233
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_HEADER_FILE
Language=English
Error preparing C header file.
.

MessageId=0x234
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_HEADER_FILE
Language=English
Error saving C header file.
.

MessageId=0x235
Severity=Fail
Facility=ITF
SymbolicName=PH_E_UNREACHABLE_CODE
Language=English
Unreachable code reached.
.

MessageId=0x236
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVARIANT_CHECK_FAILED
Language=English
Internal invariant check failed.
.

MessageId=0x237
Severity=Fail
Facility=ITF
SymbolicName=PH_E_OVERFLOWED_HEADER_FILE_MAPPING_SIZE
Language=English
The calculated C header file size exceeded 4GB.
.

MessageId=0x238
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_BASE_OUTPUT_DIRECTORY_NOT_SET
Language=English
Base output directory has not been set.
.

MessageId=0x239
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_LOCKED
Language=English
The context is locked.
.

MessageId=0x23a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_RESET_FAILED
Language=English
Failed to reset context.
.

MessageId=0x23b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_SET_BASE_OUTPUT_DIRECTORY_FAILED
Language=English
Failed to set context output directory.
.

MessageId=0x23c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NO_TABLE_CREATED_OR_LOADED
Language=English
The table has not been created or loaded.
.

MessageId=0x23d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_PATHS_ALREADY_INITIALIZED
Language=English
Paths have already been initialized for this table instance.
.

MessageId=0x23e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_TABLE_INFO_STREAM
Language=English
Error preparing :Info stream.
.

MessageId=0x23f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_TABLE_INFO_STREAM
Language=English
Error saving :Info stream.
.

MessageId=0x240
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_FILE
Language=English
Error saving C source file.
.

MessageId=0x241
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_KEYS_FILE
Language=English
Error saving C source keys file.
.

MessageId=0x242
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_TABLE_DATA_FILE
Language=English
Error saving C source table data file.
.

MessageId=0x243
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_CLOSED
Language=English
The file has already been closed.
.

MessageId=0x244
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_NOT_OPEN
Language=English
The file has not been opened yet, or has been closed.
.

MessageId=0x245
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_LOCKED
Language=English
The file is locked.
.

MessageId=0x246
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_LOCKED
Language=English
The keys are locked.
.

MessageId=0x247
Severity=Fail
Facility=ITF
SymbolicName=PH_E_MAPPING_SIZE_LESS_THAN_OR_EQUAL_TO_CURRENT_SIZE
Language=English
Mapping size is less than or equal to current file size.
.

MessageId=0x248
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_READONLY
Language=English
The file is readonly.
.

MessageId=0x249
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_VIEW_CREATED
Language=English
A file view has already been created.
.

MessageId=0x24a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_VIEW_MAPPED
Language=English
A file view has already been mapped.
.

MessageId=0x24b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_MAPPING_SIZE_IS_ZERO
Language=English
The mapping size for the file is zero.
.

MessageId=0x24c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_MAPPING_SIZE_NOT_SYSTEM_ALIGNED
Language=English
Mapping size is not aligned to the system allocation granularity.
.

MessageId=0x24d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_MAPPING_SIZE_NOT_LARGE_PAGE_ALIGNED
Language=English
Mapping size is not aligned to the large page granularity.
.

MessageId=0x24e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_ALREADY_OPEN
Language=English
An existing file has already been loaded or created for this file instance.
.

MessageId=0x24f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_FILE_LOAD_FLAGS
Language=English
Invalid file load flags.
.

MessageId=0x250
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_ALREADY_CLOSED
Language=English
File already closed.
.

MessageId=0x251
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_EMPTY
Language=English
The file is empty.
.

MessageId=0x252
Severity=Fail
Facility=ITF
SymbolicName=PH_E_PATH_PARTS_EXTRACTION_FAILED
Language=English
Failed to extract the path into parts.
.

MessageId=0x253
Severity=Fail
Facility=ITF
SymbolicName=PH_E_PATH_LOCKED
Language=English
Path is locked.
.

MessageId=0x254
Severity=Fail
Facility=ITF
SymbolicName=PH_E_EXISTING_PATH_LOCKED
Language=English
Existing path parameter is locked.
.

MessageId=0x255
Severity=Fail
Facility=ITF
SymbolicName=PH_E_PATH_ALREADY_SET
Language=English
A path has already been set for this instance.
.

MessageId=0x256
Severity=Fail
Facility=ITF
SymbolicName=PH_E_EXISTING_PATH_NO_PATH_SET
Language=English
Existing path parameter has not had a path set.
.

MessageId=0x257
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NO_PATH_SET
Language=English
No path set.
.

MessageId=0x258
Severity=Fail
Facility=ITF
SymbolicName=PH_E_STRING_BUFFER_OVERFLOW
Language=English
An internal string buffer has overflowed.
.

MessageId=0x259
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SOURCE_PATH_LOCKED
Language=English
Source path parameter is locked.
.

MessageId=0x25a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SOURCE_PATH_NO_PATH_SET
Language=English
Source path parameter had no path set.
.

MessageId=0x25b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TABLE
Language=English
Invalid table.
.

MessageId=0x25c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TABLE_CREATE_FLAGS
Language=English
Invalid table create flags.
.

MessageId=0x25d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_FILE
Language=English
Error preparing C source file.
.

MessageId=0x25e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_KEYS_FILE
Language=English
Error preparing C source keys file.
.

MessageId=0x25f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_TABLE_DATA_FILE
Language=English
Error preparing C source table data file..
.

MessageId=0x260
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_NEVER_OPENED
Language=English
The file has never been opened.
.

MessageId=0x261
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_NO_RENAME_SCHEDULED
Language=English
The file has not had a rename operation scheduled.
.

MessageId=0x262
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_NOT_CLOSED
Language=English
The file has not yet been closed.
.

MessageId=0x263
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_FILE_WORK_ID
Language=English
Invalid file work ID.
.

MessageId=0x264
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_END_OF_FILE
Language=English
Invalid end of file (less than or equal to 0).
.

MessageId=0x265
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NEW_EOF_LESS_THAN_OR_EQUAL_TO_CURRENT_EOF
Language=English
New end-of-file is less than or equal to current end-of-file.
.

MessageId=0x266
Severity=Fail
Facility=ITF
SymbolicName=PH_E_RENAME_PATH_IS_SAME_AS_CURRENT_PATH
Language=English
The rename path equivalent to the existing path.
.

MessageId=0x267
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_FILE_CREATE_FLAGS
Language=English
Invalid file create flags.
.

MessageId=0x268
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_INTERFACE_ID
Language=English
Invalid interface ID.
.

MessageId=0x269
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NO_TLS_CONTEXT_SET
Language=English
PerfectHashTlsEnsureContext() was called but no TLS context was set.
.

MessageId=0x26a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NOT_GLOBAL_INTERFACE_ID
Language=English
The interface ID provided is not a global interface.
.

MessageId=0x26b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_VALUE_SIZE
Language=English
Invalid value size.
.

MessageId=0x26c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_ALREADY_BEING_EXTENDED
Language=English
A file extension operation is already in progress.
.

MessageId=0x26d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_COLLISIONS_ENCOUNTERED_DURING_GRAPH_VERIFICATION
Language=English
Collisions encountered during graph verification.
.

MessageId=0x26e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NUM_ASSIGNMENTS_NOT_EQUAL_TO_NUM_KEYS_DURING_GRAPH_VERIFICATION
Language=English
The number of value assignments did not equal the number of keys during graph verification.
.

MessageId=0x26f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_NUMBER_OF_SEEDS
Language=English
Invalid number of seeds.
.

MessageId=0x270
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_BASE_OUTPUT_DIRECTORY_ALREADY_SET
Language=English
Base output directory already set.
.

MessageId=0x271
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_ALREADY_CLOSED
Language=English
The directory has already been closed.
.

MessageId=0x272
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_NOT_SET
Language=English
The directory has not been opened yet, or has been closed.
.

MessageId=0x273
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_LOCKED
Language=English
The directory is locked.
.

MessageId=0x274
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_ALREADY_SET
Language=English
The directory is already set.
.

MessageId=0x275
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_DOES_NOT_EXIST
Language=English
Directory does not exist.
.

MessageId=0x276
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_DIRECTORY_OPEN_FLAGS
Language=English
Invalid directory open flags.
.

MessageId=0x277
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_DIRECTORY_CREATE_FLAGS
Language=English
Invalid directory create flags.
.

MessageId=0x278
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_NEVER_SET
Language=English
The directory was never set.
.

MessageId=0x279
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_READONLY
Language=English
The directory is readonly.
.

MessageId=0x27a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_NO_RENAME_SCHEDULED
Language=English
The directory has not had a rename operation scheduled.
.

MessageId=0x27b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_NOT_CLOSED
Language=English
Directory is not closed.
.

MessageId=0x27c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_ALREADY_ADDED_TO_A_DIRECTORY
Language=English
The file has already been added to a directory.
.

MessageId=0x27d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_ADDED_TO_DIFFERENT_DIRECTORY
Language=English
The file was added to a different directory.
.

MessageId=0x27e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_RENAME_ALREADY_SCHEDULED
Language=English
Directory rename already scheduled.
.

MessageId=0x27f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_NOT_ADDED_TO_DIRECTORY
Language=English
The file has not been added to a directory.
.

MessageId=0x280
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DIRECTORY_CLOSED
Language=English
Directory is closed.
.

MessageId=0x281
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CREATE_RANDOM_OBJECT_NAMES_LENGTH_OF_NAME_TOO_SHORT
Language=English
LengthOfNameInChars parameter too short.
.

MessageId=0x282
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_VCPROJECT_DLL_FILE
Language=English
Error preparing Dll.vcxproj file.
.

MessageId=0x283
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_SUPPORT_FILE
Language=English
Error preparing C source support file.
.

MessageId=0x284
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_TEST_FILE
Language=English
Error preparing C source test file.
.

MessageId=0x285
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_TEST_EXE_FILE
Language=English
Error preparing C source test exe file.
.

MessageId=0x286
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_VCPROJECT_TEST_EXE_FILE
Language=English
Error preparing TestExe.vcxproj file.
.

MessageId=0x287
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_BENCHMARK_FULL_FILE
Language=English
Error preparing C source benchmark full file.
.

MessageId=0x288
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_BENCHMARK_FULL_EXE_FILE
Language=English
Error preparing C source benchmark full exe file.
.

MessageId=0x289
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_VCPROJECT_BENCHMARK_FULL_EXE_FILE
Language=English
Error preparing BenchmarkFullExe.vcxproj file.
.

MessageId=0x28a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_BENCHMARK_INDEX_FILE
Language=English
Error preparing C source benchmark index file.
.

MessageId=0x28b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_BENCHMARK_INDEX_EXE_FILE
Language=English
Error preparing C source benchmark index exe file.
.

MessageId=0x28c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_VCPROJECT_BENCHMARK_INDEX_EXE_FILE
Language=English
Error preparing BenchmarkIndexExe.vcxproj file.
.

MessageId=0x28d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_BUILD_SOLUTION_BATCH_FILE
Language=English
Error preparing build solution batch file.
.

MessageId=0x28e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_HEADER_COMPILED_PERFECT_HASH_FILE
Language=English
Error preparing C header CompiledPerfectHash.h file.
.

MessageId=0x28f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_VCPROPS_COMPILED_PERFECT_HASH_FILE
Language=English
Error preparing CompiledPerfectHash.props file.
.

;//
;// Spare IDs: 0x290, 0x291.
;//

MessageId=0x292
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_VCPROJECT_DLL_FILE
Language=English
Error saving Dll.vcxproj file.
.

MessageId=0x293
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_SUPPORT_FILE
Language=English
Error saving C source support file.
.

MessageId=0x294
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_TEST_FILE
Language=English
Error saving C source test file.
.

MessageId=0x295
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_TEST_EXE_FILE
Language=English
Error saving C source test exe file.
.

MessageId=0x296
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_VCPROJECT_TEST_EXE_FILE
Language=English
Error saving TestExe.vcxproj file.
.

MessageId=0x297
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_BENCHMARK_FULL_FILE
Language=English
Error saving C source benchmark full file.
.

MessageId=0x298
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_BENCHMARK_FULL_EXE_FILE
Language=English
Error saving C source benchmark full exe file.
.

MessageId=0x299
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_VCPROJECT_BENCHMARK_FULL_EXE_FILE
Language=English
Error saving BenchmarkFullExe.vcxproj file.
.

MessageId=0x29a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_BENCHMARK_INDEX_FILE
Language=English
Error saving C source benchmark index file.
.

MessageId=0x29b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_BENCHMARK_INDEX_EXE_FILE
Language=English
Error saving C source benchmark index exe file.
.

MessageId=0x29c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_VCPROJECT_BENCHMARK_INDEX_EXE_FILE
Language=English
Error saving BenchmarkIndexExe.vcxproj file.
.

MessageId=0x29d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_BUILD_SOLUTION_BATCH_FILE
Language=English
Error saving build solution batch file.
.

MessageId=0x29e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_HEADER_COMPILED_PERFECT_HASH_FILE
Language=English
Error saving C header CompiledPerfectHash.h file.
.

MessageId=0x29f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_VCPROPS_COMPILED_PERFECT_HASH_FILE
Language=English
Error saving CompiledPerfectHash.props file.
.

MessageId=0x300
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_MAIN_WORK_LIST_EMPTY
Language=English
SubmitThreadpoolWork() was called against the main work pool, but no corresponding work item was present on the main work list.
.

MessageId=0x301
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_FILE_WORK_LIST_EMPTY
Language=English
SubmitThreadpoolWork() was called against the file work pool, but no corresponding work item was present on the file work list.
.

MessageId=0x302
Severity=Fail
Facility=ITF
SymbolicName=PH_E_GUARDED_LIST_EMPTY
Language=English
The guarded list is empty.
.

MessageId=0x303
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CHUNK_OP
Language=English
Invalid chunk op.
.

MessageId=0x304
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CHUNK_STRING
Language=English
Invalid chunk string.
.

MessageId=0x305
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_HEADER_STDAFX_FILE
Language=English
Error preparing C header stdafx.h file.
.

MessageId=0x306
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_HEADER_STDAFX_FILE
Language=English
Error saving C header stdafx.h file.
.

MessageId=0x307
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_STDAFX_FILE
Language=English
Error preparing C source stdafx.c file.
.

MessageId=0x308
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_STDAFX_FILE
Language=English
Error saving C source stdafx.c file.
.

MessageId=0x309
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_FILE_ALREADY_PREPARED
Language=English
Context file already prepared.
.

MessageId=0x30a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_VSSOLUTION_FILE
Language=English
Error preparing VS Solution .sln file.
.

MessageId=0x30b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_VSSOLUTION_FILE
Language=English
Error saving VS Solution .sln file.
.

MessageId=0x30c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_UUID_STRING
Language=English
Invalid UUID string.
.

MessageId=0x30d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NO_INDEX_IMPL_C_STRING_FOUND
Language=English
No Index() routine raw C string found for the current algorithm, hash function and masking type..
.

MessageId=0x30e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_HEADER_SUPPORT_FILE
Language=English
Error preparing C header support file.
.

MessageId=0x30f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_HEADER_SUPPORT_FILE
Language=English
Error saving C header support file.
.

MessageId=0x310
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_HEADER_COMPILED_PERFECT_HASH_MACRO_GLUE_FILE
Language=English
Error preparing C header CompiledPerfectHashMacroGlue.h file.
.

MessageId=0x311
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_HEADER_COMPILED_PERFECT_HASH_MACRO_GLUE_FILE
Language=English
Error saving C header CompiledPerfectHashMacroGlue.h file.
.

MessageId=0x312
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_COMPILATION_FAILED
Language=English
Table compilation failed.
.

MessageId=0x313
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_NOT_CREATED
Language=English
Table not created.
.

MessageId=0x314
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TOO_MANY_EDGES
Language=English
Too many edges.
.

MessageId=0x315
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TOO_MANY_VERTICES
Language=English
Too many vertices.
.

MessageId=0x316
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TOO_MANY_BITS_FOR_BITMAP
Language=English
Too many bits for bitmap.
.

MessageId=0x317
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TOO_MANY_TOTAL_EDGES
Language=English
Too many total edges.
.

MessageId=0x318
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NUM_VERTICES_LESS_THAN_OR_EQUAL_NUM_EDGES
Language=English
Number of vertices is less than or equal to the number of edges.
.

;//
;// Disabled 8th Nov 2018: changed to PH_I_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT.
;// MessageId=0x319
;// Severity=Fail
;// Facility=ITF
;// SymbolicName=PH_E_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT
;// Language=English
;// Create table routine received shutdown event.
;// .

MessageId=0x31a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NO_MORE_SEEDS
Language=English
No more seed data available.
.

MessageId=0x31b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_GRAPH_NO_INFO_SET
Language=English
No graph information has been set for graph.
.

;//
;// Disabled 30th Oct 2018: changed to PH_S_TABLE_RESIZE_IMMINENT.
;// MessageId=0x31c
;// Severity=Fail
;// Facility=ITF
;// SymbolicName=PH_E_TABLE_RESIZE_IMMINENT
;// Language=English
;// Table resize imminent.
;// .

;//
;// Disabled 31st Dec 2018: obsolete after refactoring of table create params.  ;// MessageId=0x31d
;// Severity=Fail
;// Facility=ITF
;// SymbolicName=PH_E_NUM_TABLE_CREATE_PARAMS_IS_ZERO_BUT_PARAMS_POINTER_NOT_NULL
;// Language=English
;// The number of table create parameters is zero, but table create parameters pointer is not null.
;// .

MessageId=0x31e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_CREATE_PARAMETER_VALIDATION_FAILED
Language=English
Failed to validate one or more table create parameters.
.

MessageId=0x31f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TABLE_CREATE_PARAMETER_ID
Language=English
Invalid table create parameter ID.
.

MessageId=0x320
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_BEST_COVERAGE_TYPE_ID
Language=English
Invalid best coverage type ID.
.

MessageId=0x321
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SPARE_GRAPH
Language=English
Operation invalid on spare graph.
.

MessageId=0x322
Severity=Fail
Facility=ITF
SymbolicName=PH_E_GRAPH_INFO_ALREADY_LOADED
Language=English
Graph information already loaded.
.

;//
;// Disabled 8th Nov 2018: changed to PH_I_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION
;// MessageId=0x323
;// Severity=Fail
;// Facility=ITF
;// SymbolicName=PH_E_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION
;// Language=English
;// Create table routine failed to find perfect hash solution.
;// .

MessageId=0x324
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TABLE_CREATE_PARAMETERS_FOR_FIND_BEST_GRAPH
Language=English
Find best graph was requested but one or more mandatory table create parameters were missing or invalid.
.

MessageId=0x325
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_ALREADY_MAPPED
Language=English
File is already mapped.
.

MessageId=0x326
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_ALREADY_UNMAPPED
Language=English
File is already unmapped.
.

MessageId=0x327
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FILE_NOT_MAPPED
Language=English
File not mapped.
.

MessageId=0x328
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_TABLE_FILE
Language=English
Error closing table file.
.

MessageId=0x329
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_TABLE_INFO_STREAM
Language=English
Error closing table info stream.
.

MessageId=0x32a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_HEADER_FILE
Language=English
Error closing C header file.
.

MessageId=0x32b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_FILE
Language=English
Error closing C source file.
.

MessageId=0x32c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_HEADER_STDAFX_FILE
Language=English
Error closing C header stdafx file.
.

MessageId=0x32d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_STDAFX_FILE
Language=English
Error closing C source stdafx file.
.

MessageId=0x32e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_KEYS_FILE
Language=English
Error closing C source keys file.
.

MessageId=0x32f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_TABLE_DATA_FILE
Language=English
Error closing C source table data file.
.

MessageId=0x330
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_HEADER_SUPPORT_FILE
Language=English
Error closing C header support file.
.

MessageId=0x331
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_SUPPORT_FILE
Language=English
Error closing C source support file.
.

MessageId=0x332
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_TEST_FILE
Language=English
Error closing C source test file.
.

MessageId=0x333
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_TEST_EXE_FILE
Language=English
Error closing C source test exe file.
.

MessageId=0x334
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_BENCHMARK_FULL_FILE
Language=English
Error closing C source benchmark full file.
.

MessageId=0x335
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_BENCHMARK_FULL_EXE_FILE
Language=English
Error closing C source benchmark full exe file.
.

MessageId=0x336
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_BENCHMARK_INDEX_FILE
Language=English
Error closing C source benchmark index file.
.

MessageId=0x337
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_BENCHMARK_INDEX_EXE_FILE
Language=English
Error closing C source benchmark index exe file.
.

MessageId=0x338
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_VCPROJECT_DLL_FILE
Language=English
Error closing VC project dll file.
.

MessageId=0x339
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_VCPROJECT_TEST_EXE_FILE
Language=English
Error closing VC project test exe file.
.

MessageId=0x33a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_VCPROJECT_BENCHMARK_FULL_EXE_FILE
Language=English
Error closing VC project benchmark full exe file.
.

MessageId=0x33b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_VCPROJECT_BENCHMARK_INDEX_EXE_FILE
Language=English
Error closing VC project benchmark index exe file.
.

MessageId=0x33c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_VSSOLUTION_FILE
Language=English
Error closing VS solution file.
.

MessageId=0x33d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_HEADER_COMPILED_PERFECT_HASH_FILE
Language=English
Error closing C header compiled perfect hash file.
.

MessageId=0x33e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_HEADER_COMPILED_PERFECT_HASH_MACRO_GLUE_FILE
Language=English
Error closing C header compiled perfect hash macro glue file.
.

MessageId=0x33f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_VCPROPS_COMPILED_PERFECT_HASH_FILE
Language=English
Error closing vcprops compiled perfect hash file.
.

MessageId=0x340
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_BUILD_SOLUTION_BATCH_FILE
Language=English
Error closing build solution batch file.
.

MessageId=0x341
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CONTEXT_BULK_CREATE_FLAGS
Language=English
Invalid context bulk create flags.
.

MessageId=0x342
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_BULK_CREATE_INVALID_NUM_ARGS
Language=English
Invalid number of arguments for context bulk create.
.

MessageId=0x343
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_VERIFICATION_SKIPPED
Language=English
Keys verification skipped.
.

MessageId=0x344
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NO_KEYS_FOUND_IN_DIRECTORY
Language=English
No keys found in directory.
.

MessageId=0x345
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NOT_ALL_BYTES_WRITTEN
Language=English
Not all bytes written.
.

MessageId=0x346
Severity=Fail
Facility=ITF
SymbolicName=PH_E_BULK_CREATE_CSV_HEADER_MISMATCH
Language=English
Bulk create CSV header mismatch.
.

MessageId=0x347
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_PATH_CREATE_FLAGS
Language=English
Invalid path create flags.
.

MessageId=0x348
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_REQUIRED_FOR_TABLE_TEST
Language=English
Keys required for table test.
.

MessageId=0x349
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CONTEXT_TABLE_CREATE_INVALID_NUM_ARGS
Language=English
Invalid number of arguments for context table create.
.

MessageId=0x34a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TABLE_CREATE_CSV_HEADER_MISMATCH
Language=English
Table create CSV header mismatch.
.

MessageId=0x34b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CONTEXT_TABLE_CREATE_FLAGS
Language=English
Invalid context table create flags.
.

MessageId=0x34c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_BEST_COVERAGE_TYPE_REQUIRES_KEYS_SUBSET
Language=English
Best coverage type requires keys subset, but none was provided.
.

MessageId=0x34d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_SUBSET_NOT_SORTED
Language=English
Keys subset not sorted.
.

MessageId=0x34e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_KEYS_SUBSET
Language=English
Invalid keys subset.
.

MessageId=0x34f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NOT_SORTED
Language=English
Not ordered.
.

MessageId=0x350
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DUPLICATE_DETECTED
Language=English
Duplicate detected.
.

MessageId=0x351
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DUPLICATE_VALUE_DETECTED_IN_KEYS_SUBSET
Language=English
Duplicate value detected in keys subset.
.

MessageId=0x352
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CTRL_C_PRESSED
Language=English
Ctrl-C pressed.
.

MessageId=0x353
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_MAIN_WORK_THREADPOOL_PRIORITY
Language=English
Invalid main work threadpool priority.
.

MessageId=0x354
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_FILE_WORK_THREADPOOL_PRIORITY
Language=English
Invalid file work threadpool priority.
.

MessageId=0x355
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_ENUM_ID
Language=English
Invalid perfect hash enum ID.
.

MessageId=0x356
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_ENUM_TYPE_NAME
Language=English
Invalid perfect hash enum type name.
.

MessageId=0x357
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CPU_ARCH_NAME
Language=English
Invalid CPU architecture name.
.

MessageId=0x358
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_INTERFACE_NAME
Language=English
Invalid interface name.
.

MessageId=0x359
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_ALGORITHM_NAME
Language=English
Invalid algorithm name.
.

MessageId=0x35a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_HASH_FUNCTION_NAME
Language=English
Invalid hash function name.
.

MessageId=0x35b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_MASK_FUNCTION_NAME
Language=English
Invalid mask function name.
.

MessageId=0x35c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_BEST_COVERAGE_TYPE_NAME
Language=English
Invalid best coverage type name.
.

MessageId=0x35d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TABLE_CREATE_PARAMETER_NAME
Language=English
Invalid table create parameter name.
.

MessageId=0x35e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_COMMANDLINE_ARG
Language=English
Invalid command line argument: %1!wZ!
.

MessageId=0x35f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_COMMANDLINE_ARG_MISSING_VALUE
Language=English
Command line argument missing value: %1!wZ!
.

MessageId=0x360
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TABLE_CREATE_PARAMETERS
Language=English
Invalid table create parameters.
.

MessageId=0x361
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_SEEDS
Language=English
Invalid seeds.
.

MessageId=0x362
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_USER_SEEDS_ELEMENT_SIZE
Language=English
Invalid user seed element size.
.

MessageId=0x363
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_SEED_MASKS_STRUCTURE_SIZE
Language=English
Invalid seed masks structure size.
.

MessageId=0x364
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_DOWNSIZED_KEYS_FILE
Language=English
Error preparing C source downsized keys file.
.

MessageId=0x365
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_DOWNSIZED_KEYS_FILE
Language=English
Error saving C source downsized keys file.
.

MessageId=0x366
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_DOWNSIZED_KEYS_FILE
Language=English
Error closing C source downsized keys file.
.

MessageId=0x367
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_HEADER_TYPES_FILE
Language=English
Error preparing C source table values file.
.

MessageId=0x368
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_HEADER_TYPES_FILE
Language=English
Error saving C source table values file.
.

MessageId=0x369
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_HEADER_TYPES_FILE
Language=English
Error closing C source table values file.
.

MessageId=0x36a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_VALUE_SIZE_IN_BYTES_PARAMETER
Language=English
Invalid value size in bytes parameter.
.

MessageId=0x36b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_TABLE_VALUES_FILE
Language=English
Error preparing C source table values file.
.

MessageId=0x36c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_TABLE_VALUES_FILE
Language=English
Error saving C source table values file.
.

MessageId=0x36d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_TABLE_VALUES_FILE
Language=English
Error closing C source table values file.
.

MessageId=0x36e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NO_PATH_EXTENSION_PRESENT
Language=English
No path extension present.
.

MessageId=0x36f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_MAKEFILE_FILE
Language=English
Error preparing Makefile file.
.

MessageId=0x370
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_MAKEFILE_MAIN_MK_FILE
Language=English
Error preparing Makefile main.mk file.
.

MessageId=0x371
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_MAKEFILE_LIB_MK_FILE
Language=English
Error preparing Makefile Lib.mk file.
.

MessageId=0x372
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_MAKEFILE_SO_MK_FILE
Language=English
Error preparing Makefile So.mk file.
.

MessageId=0x373
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_MAKEFILE_TEST_MK_FILE
Language=English
Error preparing Makefile Test.mk file.
.

MessageId=0x374
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_MAKEFILE_BENCHMARK_INDEX_MK_FILE
Language=English
Error preparing Makefile BenchmarkIndex.mk file.
.

MessageId=0x375
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_MAKEFILE_BENCHMARK_FULL_MK_FILE
Language=English
Error preparing Makefile BenchmarkFull.mk file.
.

MessageId=0x376
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_HEADER_NO_SAL2_FILE
Language=English
Error preparing C header no_sal2.h file.
.

MessageId=0x377
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_MAKEFILE_FILE
Language=English
Error saving Makefile file.
.

MessageId=0x378
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_MAKEFILE_MAIN_MK_FILE
Language=English
Error saving Makefile main.mk file.
.

MessageId=0x379
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_MAKEFILE_LIB_MK_FILE
Language=English
Error saving Makefile Lib.mk file.
.

MessageId=0x37a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_MAKEFILE_SO_MK_FILE
Language=English
Error saving Makefile So.mk file.
.

MessageId=0x37b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_MAKEFILE_TEST_MK_FILE
Language=English
Error saving Makefile Test.mk file.
.

MessageId=0x37c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_MAKEFILE_BENCHMARK_INDEX_MK_FILE
Language=English
Error saving Makefile BenchmarkIndex.mk file.
.

MessageId=0x37d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_MAKEFILE_BENCHMARK_FULL_MK_FILE
Language=English
Error saving Makefile BenchmarkFull.mk file.
.

MessageId=0x37e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_HEADER_NO_SAL2_FILE
Language=English
Error saving C header no_sal2.h file.
.

MessageId=0x37f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_MAKEFILE_FILE
Language=English
Error closing Makefile file.
.

MessageId=0x380
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_MAKEFILE_MAIN_MK_FILE
Language=English
Error closing Makefile main.mk file.
.

MessageId=0x381
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_MAKEFILE_LIB_MK_FILE
Language=English
Error closing Makefile Lib.mk file.
.

MessageId=0x382
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_MAKEFILE_SO_MK_FILE
Language=English
Error closing Makefile So.mk file.
.

MessageId=0x383
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_MAKEFILE_TEST_MK_FILE
Language=English
Error closing Makefile Test.mk file.
.

MessageId=0x384
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_MAKEFILE_BENCHMARK_INDEX_MK_FILE
Language=English
Error closing Makefile BenchmarkIndex.mk file.
.

MessageId=0x385
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_MAKEFILE_BENCHMARK_FULL_MK_FILE
Language=English
Error closing Makefile BenchmarkFull.mk file.
.

MessageId=0x386
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_HEADER_NO_SAL2_FILE
Language=English
Error closing C header no_sal2.h file.
.

MessageId=0x387
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INITIAL_RESIZES_EXCEEDS_MAX_RESIZES
Language=English
Initial number of table resizes exceeds maximum table resizes limit.
.

MessageId=0x388
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INITIAL_RESIZES_NOT_SUPPORTED_FOR_MODULUS_MASKING
Language=English
Initial number of table resizes not supported for modulus masking.
.

MessageId=0x389
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_NUMBER_OF_SEED_MASK_COUNT_ELEMENTS
Language=English
Invalid number of seed mask count elements.
.

MessageId=0x38a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_NUMBER_OF_SEED_MASK_COUNTS
Language=English
Invalid number of seed mask counts.
.

MessageId=0x38b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_SEED3_BYTE1_MASK_COUNTS
Language=English
Invalid counts for seed 3 byte 1 mask.
.

MessageId=0x38c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_SEED3_BYTE2_MASK_COUNTS
Language=English
Invalid counts for seed 3 byte 2 mask.
.

MessageId=0x38d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SEED_MASK_COUNT_TOTAL_IS_ZERO
Language=English
Seed mask count total is zero.
.

MessageId=0x38e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SEED_MASK_COUNT_TOTAL_EXCEEDS_MAX_ULONG
Language=English
Seed mask count total exceeds 32 bits.
.

MessageId=0x38f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_GRAPH_VERTEX_COLLISION_FAILURE
Language=English
Graph vertex collision failure.
.

MessageId=0x390
Severity=Fail
Facility=ITF
SymbolicName=PH_E_GRAPH_CYCLIC_FAILURE
Language=English
Cyclic graph failure.
.

MessageId=0x391
Severity=Fail
Facility=ITF
SymbolicName=PH_E_HASH_ALL_KEYS_FIRST_INCOMPAT_WITH_ORIG_SEEDED_HASH_ROUTINES
Language=English
--HashAllKeysFirst is incompatible with --UseOriginalSeededHashRoutines.
.

MessageId=0x392
Severity=Fail
Facility=ITF
SymbolicName=PH_E_VERTEX_PAIR_FLAGS_REQUIRE_HASH_ALL_KEYS_FIRST
Language=English
---HashAllKeysFirst is required when specifying --TryLargePagesForVertexPairs, --EnableWriteCombineForVertexPairs or --RemoveWriteCombineAfterSuccessfulHashKeys.
.

MessageId=0x393
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CANT_WRITE_COMBINE_VERTEX_PAIRS_WHEN_LARGE_PAGES
Language=English
--EnableWriteCombineForVertexPairs conflicts with --TryLargePagesForVertexPairs (write-combining is not supported for memory backed by large pages).
.

MessageId=0x394
Severity=Fail
Facility=ITF
SymbolicName=PH_E_REMOVE_WRITE_COMBINE_REQUIRES_ENABLE_WRITE_COMBINE
Language=English
--RemoveWriteCombineAfterSuccessfulHashKeys requires --EnableWriteCombineForVertexPairs to be specified.
.

MessageId=0x395
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NVCUDA_DLL_LOAD_SYMBOLS_FAILED
Language=English
LoadSymbols failed for nvcuda.dll.
.

MessageId=0x396
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NVCUDA_DLL_LOAD_LIBRARY_FAILED
Language=English
LoadLibrary failed for nvcuda.dll.  Make sure it is in your PATH environment variable.
.

MessageId=0x397
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NVCUDA_DLL_LOAD_SYMBOLS_FAILED_TO_LOAD_ALL_SYMBOLS
Language=English
Failed to load all expected symbols from nvcuda.dll.
.

MessageId=0x398
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CUDA_DRIVER_API_CALL_FAILED
Language=English
CUDA Driver API call failed.
.

MessageId=0x399
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_DEVICE_ORDINALS_NOT_SORTED
Language=English
CuDeviceOrdinals not sorted.
.

MessageId=0x39a
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_DEVICE_ORDINALS
Language=English
Invalid CuDeviceOrdinals.
.

MessageId=0x39b
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DUPLICATE_VALUE_DETECTED_IN_CU_DEVICE_ORDINALS
Language=English
Duplicate value detected in CuDeviceOrdinals.
.

MessageId=0x39c
Severity=Fail
Facility=ITF
SymbolicName=PH_E_KEYS_ALREADY_COPIED_TO_A_DIFFERENT_CU_DEVICE
Language=English
Keys were already copied to a different device.
.

MessageId=0x39d
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FAILED_TO_GENERATE_RANDOM_BYTES
Language=English
Failed to generate random bytes.
.

MessageId=0x39e
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CURAND_DLL_LOAD_SYMBOLS_FAILED
Language=English
LoadSymbols failed for curand64_NM.dll.
.

MessageId=0x39f
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CURAND_DLL_LOAD_LIBRARY_FAILED
Language=English
LoadLibrary failed for curand64_NM.dll.  Make sure it is in your PATH environment variable.
.

MessageId=0x3a0
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CURAND_DLL_LOAD_SYMBOLS_FAILED_TO_LOAD_ALL_SYMBOLS
Language=English
Failed to load all expected symbols from curand64_NM.dll.
.

MessageId=0x3a1
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_SOLUTIONS_FOUND_RATIO
Language=English
Invalid SolutionsFoundRatio; must be a double less than 1.0 and greater than 0.0.
.

;//
;// 0x3a2 -> 0x3bf reserved for CUDA.
;//

MessageId=0x3a2
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_CONCURRENCY_EXCEEDS_MAX_CONCURRENCY
Language=English
CuConcurrency exceeds MaximumConcurrency.
.

MessageId=0x3a3
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CUDA_OUT_OF_MEMORY
Language=English
The CUDA device is out of memory.
.

MessageId=0x3a4
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_DEVICES
Language=English
Invalid --CuDevices.
.

MessageId=0x3a5
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_DEVICES_BLOCKS_PER_GRID
Language=English
Invalid --CuDevicesBlocksPerGrid.
.

MessageId=0x3a6
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_DEVICES_THREADS_PER_BLOCK
Language=English
Invalid --CuDevicesThreadsPerBlock.
.

MessageId=0x3a7
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_DEVICES_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS
Language=English
Invalid --CuDevicesKernelRuntimeTargetInMilliseconds.
.

MessageId=0x3a8
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_CONCURRENCY
Language=English
--CuConcurrency must be greater than 0 and less than or equal to maximum concurrency.
.

MessageId=0x3a9
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_CONCURRENCY_MANDATORY_FOR_SELECTED_ALGORITHM
Language=English
--CuConcurrency is mandatory for the selected algorithm.
.

MessageId=0x3aa
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_BLOCKS_PER_GRID_REQUIRES_CU_DEVICES
Language=English
--CuDevicesBlocksPerGrid requires --CuDevices.
.

MessageId=0x3ab
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_THREADS_PER_BLOCK_REQUIRES_CU_DEVICES
Language=English
--CuDevicesThreadsPerBlock requires --CuDevices.
.

MessageId=0x3ac
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS_REQUIRES_CU_DEVICES
Language=English
--CuDevicesKernelRuntimeTargetInMilliseconds requires --CuDevices.
.

MessageId=0x3ad
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_BLOCKS_PER_GRID_COUNT_MUST_MATCH_CU_DEVICES_COUNT
Language=English
Number of values supplied to --CuDevicesBlocksPerGrid must match the number of values supplied to --CuDevices.
.

MessageId=0x3ae
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_THREADS_PER_BLOCK_COUNT_MUST_MATCH_CU_DEVICES_COUNT
Language=English
Number of values supplied to --CuDevicesThreadsPerBlock must match the number of values supplied to --CuDevices.
.

MessageId=0x3af
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_KERNEL_RUNTIME_TARGET_IN_MILLISECONDS_COUNT_MUST_MATCH_CU_DEVICES_COUNT
Language=English
Number of values supplied to --CuDevicesKernelRuntimeTargetInMilliseconds must match the number of values supplied to --CuDevices.
.

MessageId=0x3b0
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_DEVICES_COUNT_MUST_MATCH_CU_CONCONCURRENCY
Language=English
An explicit --CuDevices list must contain between one and --CuConcurrency device ordinals.
.

MessageId=0x3b2
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_NUMBER_OF_RANDOM_HOST_SEEDS
Language=English
Invalid --CuNumberOfRandomHostSeeds.
.

MessageId=0x3b3
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_CUDA_DEV_RUNTIME_LIB_PATH_MANDATORY
Language=English
--CuCudaDevRuntimeLibPath is mandatory for this algorithm.
.

MessageId=0x3b4
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CU_KERNEL_SOLVE_LOOP_INVALID_DIMENSIONS
Language=English
Invalid launch dimensions for initial solving loop CUDA kernel.  This kernel must be launched with a single thread.
.

MessageId=0x3b5
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_RNG_ID
Language=English
Invalid CU RNG ID.
.

MessageId=0x3b6
Severity=Fail
Facility=ITF
SymbolicName=PH_E_UNIMPLEMENTED_CU_RNG_ID
Language=English
Unimplemented CU RNG ID.
.

MessageId=0x3b7
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_CU_RNG_NAME
Language=English
Invalid CU RNG name.
.

;//
;// 0x3bf end of CUDA.
;//
;// 0x3c0 next set of IDs.
;//

MessageId=0x3c0
Severity=Fail
Facility=ITF
SymbolicName=PH_E_DUPLICATE_TABLE_CREATE_PARAMETER_DETECTED
Language=English
Duplicate table create parameter detected.
.

MessageId=0x3c1
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_GRAPH_IMPL
Language=English
Invalid value for --GraphImpl.  Valid values: 1, 2, 3.  (Default: 3.)
.

MessageId=0x3c2
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_RNG_NAME
Language=English
Invalid RNG name.
.

MessageId=0x3c3
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_RNG_FLAGS
Language=English
Invalid RNG flags.
.

MessageId=0x3c4
Severity=Fail
Facility=ITF
SymbolicName=PH_E_RNG_USE_RANDOM_START_SEED_CONFLICTS_WITH_RNG_SEED
Language=English
--RngUseRandomStartSeed conflicts with --RngSeed.
.

MessageId=0x3c5
Severity=Fail
Facility=ITF
SymbolicName=PH_E_RNG_GENERATE_RANDOM_BYTES_INVALID_BUFFER_SIZE
Language=English
Invalid size of buffer passed to GenerateRandomBytes() function; must be greater than 0, less than ULONG_MAX, and a multiple of 4.
.

MessageId=0x3c6
Severity=Fail
Facility=ITF
SymbolicName=PH_E_RNG_NOT_INITIALIZED
Language=English
An RNG must be initialized before it can be used.
.

MessageId=0x3c7
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_FIXED_ATTEMPTS
Language=English
Invalid FixedAttempts.
.

MessageId=0x3c8
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_MIN_ATTEMPTS
Language=English
Invalid MinAttempts.
.

MessageId=0x3c9
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_MAX_ATTEMPTS
Language=English
Invalid MaxAttempts.
.

MessageId=0x3ca
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FIXED_ATTEMPTS_CONFLICTS_WITH_MINMAX_ATTEMPTS
Language=English
FixedAttempts conflicts with MinAttempts/MaxAttempts.
.

MessageId=0x3cb
Severity=Fail
Facility=ITF
SymbolicName=PH_E_MIN_ATTEMPTS_EXCEEDS_MAX_ATTEMPTS
Language=English
MinAttempts must be less than or equal to MaxAttempts.
.

MessageId=0x3cc
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FIXED_ATTEMPTS_CONFLICTS_WITH_FIND_BEST_GRAPH
Language=English
FixedAttempts conflicts with FindBestGraph.
.

MessageId=0x3cd
Severity=Fail
Facility=ITF
SymbolicName=PH_E_MIN_ATTEMPTS_CONFLICTS_WITH_FIND_BEST_GRAPH
Language=English
MinAttempts conflicts with FindBestGraph.
.

MessageId=0x3ce
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TARGET_NUMBER_OF_SOLUTIONS
Language=English
Invalid TargetNumberOfSolutions.
.

MessageId=0x3cf
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TARGET_NUMBER_OF_SOLUTIONS_CONFLICTS_WITH_FIND_BEST_GRAPH
Language=English
TargetNumberOfSolutions conflicts with FindBestGraph.
.

MessageId=0x3d0
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TARGET_NUMBER_OF_SOLUTIONS_EXCEEDS_MIN_ATTEMPTS
Language=English
TargetNumberOfSolutions exceeds MinAttempts.
.

MessageId=0x3d1
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TRY_USE_AVX2_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST
Language=English
---HashAllKeysFirst is required when specifying --TryUseAvx2HashFunction.
.

MessageId=0x3d2
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TRY_USE_AVX512_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST
Language=English
---HashAllKeysFirst is required when specifying --TryUseAvx512HashFunction.
.

MessageId=0x3d3
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_REMARK
Language=English
--Remark must not contain commas.
.

MessageId=0x3d4
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_MAX_SOLVE_TIME_IN_SECONDS
Language=English
Invalid --MaxSolveTimeInSeconds.
.

MessageId=0x3d5
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SELF_TEST_OF_HASH_TABLE_FAILED
Language=English
Creation of the hash table was successful, but a failure was encountered during the post-create self-test routine.
.

MessageId=0x3d6
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_AUTO_RESIZE_WHEN_KEYS_TO_EDGES_RATIO_EXCEEDS
Language=English
Invalid value for --AutoResizeWhenKeysToEdgesRatioExceeds
.

MessageId=0x3d7
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SILENT_INCOMPATIBLE_WITH_QUIET
Language=English
--Silent is incompatible with --Quiet.
.

MessageId=0x3d8
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FAILED_TO_LOAD_FUNCTION_HOOK_CALLBACK_DLL
Language=English
Failed to load the provided function hook callback DLL.
.

MessageId=0x3d9
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FAILED_TO_GET_ADDRESS_OF_FUNCTION_HOOK_CALLBACK
Language=English
Failed to obtain the address of the requested function from the function hook callback DLL.
.

MessageId=0x3da
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FAILED_TO_GET_ADDRESS_OF_SET_FUNCTION_ENTRY_CALLBACK
Language=English
Failed to obtain the address of SetFunctionEntryCallback from FunctionHook.dll.
.

MessageId=0x3db
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FAILED_TO_GET_ADDRESS_OF_CLEAR_FUNCTION_ENTRY_CALLBACK
Language=English
Failed to obtain the address of ClearFunctionEntryCallback from FunctionHook.dll.
.

MessageId=0x3dc
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FAILED_TO_LOAD_FUNCTION_HOOK_DLL
Language=English
Failed to load the function hook DLL.
.

MessageId=0x3dd
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_NUMBER_OF_CONDITIONALS
Language=English
Encountered incorrect number of conditionals during chunk processing.
.

MessageId=0x3de
Severity=Fail
Facility=ITF
SymbolicName=PH_E_NUMBER_OF_CONDITIONALS_MISMATCHED
Language=English
Encountered mismatched number of conditionals during chunk processing.
.


MessageId=0x3df
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_MODULE_DEF_FILE
Language=English
Error closing module def file.
.

MessageId=0x3e0
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_MODULE_DEF_FILE
Language=English
Error preparing module def file.
.

MessageId=0x3e1
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_MODULE_DEF_FILE
Language=English
Error saving module def file.
.

MessageId=0x3e2
Severity=Fail
Facility=ITF
SymbolicName=PH_E_STRING_BUFFER_TOO_SMALL
Language=English
A provided string buffer was too small to carry out the requested operation.
.

MessageId=0x3e3
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FAILED_TO_GET_ADDRESS_OF_GET_FUNCTION_ENTRY_CALLBACK
Language=English
Failed to obtain the address of GetFunctionEntryCallback from FunctionHook.dll.
.

MessageId=0x3e4
Severity=Fail
Facility=ITF
SymbolicName=PH_E_FAILED_TO_GET_ADDRESS_OF_IS_FUNCTION_ENTRY_CALLBACK_ENABLED
Language=English
Failed to obtain the address of IsFunctionEntryCallbackEnabled from FunctionHook.dll.
.

MessageId=0x3e5
Severity=Fail
Facility=ITF
SymbolicName=PH_E_LOADED_TABLE_VERTEX_COLLISION_FAILURE_DURING_INDEX
Language=English
Loaded table vertex collision failure during Index() routine.
.

MessageId=0x3e6
Severity=Fail
Facility=ITF
SymbolicName=PH_E_BEST_COVERAGE_TYPE_MUST_COME_BEFORE_BEST_COVERAGE_TARGET_VALUE
Language=English
--BestCoverageType must come before --BestCoverageTargetValue on the command line.
.

MessageId=0x3e7
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_BEST_COVERAGE_TARGET_VALUE
Language=English
Invalid --BestCoverageTargetValue.
.

MessageId=0x3e8
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_RNG_ID
Language=English
Invalid RNG ID.
.

MessageId=0x3e9
Severity=Fail
Facility=ITF
SymbolicName=PH_E_UNIMPLEMENTED_RNG_ID
Language=English
Unimplemented RNG ID.
.

MessageId=0x3ea
Severity=Fail
Facility=ITF
SymbolicName=PH_E_UNKNOWN_DEBUGGER
Language=English
Unknown debugger.
.

MessageId=0x3eb
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_DEBUGGER_CONTEXT_FLAGS
Language=English
Invalid debugger context flags.
.

MessageId=0x3ec
Severity=Fail
Facility=ITF
SymbolicName=PH_E_PERFECT_HASH_CUDA_DLL_LOAD_SYMBOLS_FAILED
Language=English
LoadSymbols failed for PerfectHashCuda.dll.
.

MessageId=0x3ed
Severity=Fail
Facility=ITF
SymbolicName=PH_E_PERFECT_HASH_CUDA_DLL_LOAD_LIBRARY_FAILED
Language=English
LoadLibrary failed for PerfectHashCuda.dll.
.

MessageId=0x3ef
Severity=Fail
Facility=ITF
SymbolicName=PH_E_PERFECT_HASH_CUDA_DLL_LOAD_SYMBOLS_FAILED_TO_LOAD_ALL_SYMBOLS
Language=English
Failed to load all expected symbols from PerfectHashCuda.dll.
.

MessageId=0x3f0
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_GRAPH_VERTEX_PAIRS_FILE
Language=English
Error preparing graph vertex pairs file.
.

MessageId=0x3f1
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_GRAPH_VERTEX_PAIRS_FILE
Language=English
Error saving graph vertex pairs file.
.

MessageId=0x3f2
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_GRAPH_VERTEX_PAIRS_FILE
Language=English
Error closing graph vertex pairs file.
.

MessageId=0x3f3
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_GRAPH_VERTICES3_FILE
Language=English
Error preparing graph vertices3 file.
.

MessageId=0x3f4
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_GRAPH_VERTICES3_FILE
Language=English
Error saving graph vertices3 file.
.

MessageId=0x3f5
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_GRAPH_VERTICES3_FILE
Language=English
Error closing graph vertices3 file.
.

MessageId=0x3f6
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_CMAKE_LISTS_TEXT_FILE
Language=English
Error preparing CMakeLists.txt file.
.

MessageId=0x3f7
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_CMAKE_LISTS_TEXT_FILE
Language=English
Error saving CMakeLists.txt file.
.

MessageId=0x3f8
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_CMAKE_LISTS_TEXT_FILE
Language=English
Error closing CMakeLists.txt file.
.

MessageId=0x3f9
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_CUDA_SOURCE_FILE
Language=English
Error preparing CUDA source file.
.

MessageId=0x3fa
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_CUDA_SOURCE_FILE
Language=English
Error saving CUDA source file.
.

MessageId=0x3fb
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_CUDA_SOURCE_FILE
Language=English
Error closing CUDA source file.
.

MessageId=0x3fc
Severity=Fail
Facility=ITF
SymbolicName=PH_E_GRAPH_GPU_WARP_VERTEX_COLLISION_FAILURE
Language=English
Graph GPU warp vertex collision failure.
.

MessageId=0x3fd
Severity=Fail
Facility=ITF
SymbolicName=PH_E_HASH_FUNCTION_NOT_SUPPORTED_ON_GPU
Language=English
Requested hash function is not supported on the GPU.
.

MessageId=0x3fe
Severity=Fail
Facility=ITF
SymbolicName=PH_E_CUDA_ERROR
Language=English
CUDA API error encountered.
.

MessageId=0x3ff
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_PATH_VISIT_FLAGS
Language=English
Invalid path visit flags.
.

MessageId=0x400
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_PATH
Language=English
Invalid path.
.

MessageId=0x401
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_CPP_SOURCE_UNITY_FILE
Language=English
Error preparing C++ source unity file.
.

MessageId=0x402
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_CPP_SOURCE_UNITY_FILE
Language=English
Error saving C++ source unity file.
.

MessageId=0x403
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_CPP_SOURCE_UNITY_FILE
Language=English
Error closing C++ source unity file.
.

MessageId=0x404
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_PYTHON_FILE
Language=English
Error preparing Python file.
.

MessageId=0x405
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_PYTHON_FILE
Language=English
Error saving Python file.
.

MessageId=0x406
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_PYTHON_FILE
Language=English
Error closing Python file.
.

MessageId=0x407
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_PYTHON_TEST_FILE
Language=English
Error preparing Python test file.
.

MessageId=0x408
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_PYTHON_TEST_FILE
Language=English
Error saving Python test file.
.

MessageId=0x409
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_PYTHON_TEST_FILE
Language=English
Error closing Python test file.
.

MessageId=0x40A
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_CPP_HEADER_ONLY_FILE
Language=English
Error preparing C++ header-only file.
.

MessageId=0x40B
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_CPP_HEADER_ONLY_FILE
Language=English
Error saving C++ header-only file.
.

MessageId=0x40C
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_CPP_HEADER_ONLY_FILE
Language=English
Error closing C++ header-only file.
.

MessageId=0x40D
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_CPP_HEADER_ONLY_TEST_FILE
Language=English
Error preparing C++ header-only test file.
.

MessageId=0x40E
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_CPP_HEADER_ONLY_TEST_FILE
Language=English
Error saving C++ header-only test file.
.

MessageId=0x40F
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_CPP_HEADER_ONLY_TEST_FILE
Language=English
Error closing C++ header-only test file.
.

MessageId=0x410
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_RUST_CARGO_TOML_FILE
Language=English
Error preparing Rust Cargo.toml file.
.

MessageId=0x411
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_RUST_CARGO_TOML_FILE
Language=English
Error saving Rust Cargo.toml file.
.

MessageId=0x412
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_RUST_CARGO_TOML_FILE
Language=English
Error closing Rust Cargo.toml file.
.

MessageId=0x413
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_RUST_LIB_FILE
Language=English
Error preparing Rust lib file.
.

MessageId=0x414
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_RUST_LIB_FILE
Language=English
Error saving Rust lib file.
.

MessageId=0x415
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_RUST_LIB_FILE
Language=English
Error closing Rust lib file.
.

MessageId=0x416
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_RUST_TEST_FILE
Language=English
Error preparing Rust test file.
.

MessageId=0x417
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_RUST_TEST_FILE
Language=English
Error saving Rust test file.
.

MessageId=0x418
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_RUST_TEST_FILE
Language=English
Error closing Rust test file.
.

MessageId=0x419
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_RUST_BENCH_FILE
Language=English
Error preparing Rust benchmark file.
.

MessageId=0x41A
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_RUST_BENCH_FILE
Language=English
Error saving Rust benchmark file.
.

MessageId=0x41B
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_RUST_BENCH_FILE
Language=English
Error closing Rust benchmark file.
.

MessageId=0x41C
Severity=Fail
Facility=ITF
SymbolicName=PH_E_LLVM_BACKEND_NOT_FOUND
Language=English
LLVM JIT backend library not found.
.

MessageId=0x41D
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TRY_USE_JIT_HASH_FUNC_FLAG_REQUIRE_HASH_ALL_KEYS_FIRST
Language=English
---HashAllKeysFirst is required when specifying --TryUseJitHashFunction.
.

MessageId=0x41E
Severity=Fail
Facility=ITF
SymbolicName=PH_E_SOLVE_TIMEOUT_EXPIRED
Language=English
The online table solve timeout expired before a solution was found.
.

MessageId=0x41F
Severity=Fail
Facility=ITF
SymbolicName=PH_E_PROJECTION_EXHAUSTED
Language=English
The projection search found no collision-free mapping for the requested width.
.

MessageId=0x420
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_SYSTEM_VERILOG_FILE
Language=English
Error preparing SystemVerilog file.
.

MessageId=0x421
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_SYSTEM_VERILOG_FILE
Language=English
Error saving SystemVerilog file.
.

MessageId=0x422
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_SYSTEM_VERILOG_FILE
Language=English
Error closing SystemVerilog file.
.

MessageId=0x423
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_SYSTEM_VERILOG_TEST_FILE
Language=English
Error preparing SystemVerilog test file.
.

MessageId=0x424
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_SYSTEM_VERILOG_TEST_FILE
Language=English
Error saving SystemVerilog test file.
.

MessageId=0x425
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_SYSTEM_VERILOG_TEST_FILE
Language=English
Error closing SystemVerilog test file.
.

MessageId=0x426
Severity=Fail
Facility=ITF
SymbolicName=PH_E_INVALID_TEXT_KEY
Language=English
Expected an unsigned decimal or 0x-prefixed hexadecimal key.
.

MessageId=0x427
Severity=Fail
Facility=ITF
SymbolicName=PH_E_TEXT_KEY_OVERFLOW
Language=English
The text key exceeds the selected unsigned key width.
.

MessageId=0x428
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_PREPARE_C_SOURCE_UNITY_FILE
Language=English
Prepare failed for the standalone C source file.
.

MessageId=0x429
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_SAVE_C_SOURCE_UNITY_FILE
Language=English
Save failed for the standalone C source file.
.

MessageId=0x42A
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ERROR_DURING_CLOSE_C_SOURCE_UNITY_FILE
Language=English
Close failed for the standalone C source file.
.

;// Failure counterparts for informational online solve outcomes.

MessageId=0x080
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ONLINE_CREATE_TABLE_ROUTINE_RECEIVED_SHUTDOWN_EVENT
Language=English
Create table routine received shutdown event.
.

MessageId=0x081
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ONLINE_CREATE_TABLE_ROUTINE_FAILED_TO_FIND_SOLUTION
Language=English
Create table routine failed to find perfect hash solution.
.

MessageId=0x082
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ONLINE_MAXIMUM_NUMBER_OF_TABLE_RESIZE_EVENTS_REACHED
Language=English
The maximum number of table resize events was reached before a perfect hash table solution could be found.
.

MessageId=0x083
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ONLINE_REQUESTED_NUMBER_OF_TABLE_ELEMENTS_TOO_LARGE
Language=English
The requested number of table elements was too large.
.

MessageId=0x084
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ONLINE_FAILED_TO_ALLOCATE_MEMORY_FOR_ALL_GRAPHS
Language=English
Failed to allocate memory for all graphs.
.

MessageId=0x085
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ONLINE_LOW_MEMORY
Language=English
The system is running low on free memory.
.

MessageId=0x086
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ONLINE_OUT_OF_MEMORY
Language=English
The system is out of memory.
.

MessageId=0x087
Severity=Fail
Facility=ITF
SymbolicName=PH_E_ONLINE_TABLE_CREATED_BUT_VALUES_ARRAY_ALLOC_FAILED
Language=English
The table was created successfully, however, the values array could not be allocated.  The table cannot be used.
.
