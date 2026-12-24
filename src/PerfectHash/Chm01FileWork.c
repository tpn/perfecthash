/*++

Copyright (c) 2018-2026 Trent Nelson <trent@trent.me>

Module Name:

    Chm01FileWork.c

Abstract:

    This module implement the file work callback routine for the CHM v1 algo
    implementation of the perfect hash library.

    The FileWorkCallbackChm01 routine is the main entry point for all file work
    that has been requested via FILE_WORK_ITEM structs and submitted via the
    PERFECT_HASH_CONTEXT's "file work" threadpool (in Chm01.c).

    Generic preparation, unmapping and closing functionality is also implemented
    by way of PrepareFileChm01, UnmapFileChm01 and CloseFileChm01 routines.

--*/

#include "stdafx.h"

//
// File work callback array.
//

#define EXPAND_AS_CALLBACK(         \
    Verb, VUpper, Name, Upper,      \
    EofType, EofValue,              \
    Suffix, Extension, Stream, Base \
)                                   \
    Verb##Name##Chm01,

FILE_WORK_CALLBACK_IMPL *FileCallbacks[] = {
    NULL,
    PREPARE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_CALLBACK)
    SAVE_FILE_WORK_TABLE_ENTRY(EXPAND_AS_CALLBACK)
    NULL
};

//
// Forward decls.
//

PREPARE_FILE PrepareFileChm01;
UNMAP_FILE UnmapFileChm01;
CLOSE_FILE CloseFileChm01;

PERFECT_HASH_FILE_WORK_ITEM_CALLBACK FileWorkItemCallbackChm01;

//
// Begin method implementations.
//

PERFECT_HASH_FILE_WORK_CALLBACK FileWorkCallbackChm01;

_Use_decl_annotations_
VOID
FileWorkCallbackChm01(
    PTP_CALLBACK_INSTANCE Instance,
    PPERFECT_HASH_CONTEXT Context,
    PLIST_ENTRY ListEntry
    )
/*++

Routine Description:

    This routine is the callback entry point for file-oriented work we want
    to perform in the file work threadpool context.

Arguments:

    Instance - Supplies a pointer to the callback instance for this invocation.

    Context - Supplies a pointer to the active context for the graph solving.

    ListEntry - Supplies a pointer to the list entry that was removed from the
        context's file work list head.

Return Value:

    None.

--*/
{
    PFILE_WORK_ITEM Item;

    if (!ARGUMENT_PRESENT(ListEntry)) {
        return;
    }

    Item = CONTAINING_RECORD(ListEntry, FILE_WORK_ITEM, ListEntry);

    Item->Instance = Instance;
    Item->Context = Context;

    FileWorkItemCallbackChm01(Item);
}

_Use_decl_annotations_
VOID
FileWorkItemCallbackChm01(
    PFILE_WORK_ITEM Item
    )
/*++

Routine Description:

    This routine is the callback entry point for file-oriented work we want
    to perform in the file work threadpool context.

Arguments:

    Item - Supplies a pointer to the file work item for this callback.

Return Value:

    None.

--*/
{
    PRTL Rtl;
    ULONG FileIndex;
    ULONG EventIndex;
    ULONG ContextFileIndex;
    ULONG DependentEventIndex;
    HRESULT Result = S_OK;
    PGRAPH_INFO Info;
    FILE_ID FileId;
    FILE_WORK_ID FileWorkId;
    CONTEXT_FILE_ID ContextFileId;
    PFILE_WORK_CALLBACK_IMPL Impl = NULL;
    PPERFECT_HASH_TABLE Table;
    PPERFECT_HASH_KEYS Keys;
    HANDLE Event;
    HANDLE DependentEvent = NULL;
    PPERFECT_HASH_PATH Path = NULL;
    PPERFECT_HASH_FILE *File = NULL;
    PPERFECT_HASH_FILE ContextFile = NULL;
    PPERFECT_HASH_CONTEXT Context;
    BOOLEAN IsContextFile = FALSE;
    BOOLEAN IsMakefileOrMainMkOrCMakeListsTextFile = FALSE;

    //
    // Initialize aliases.
    //

    Context = Item->Context;
    Rtl = Context->Rtl;
    Info = (PGRAPH_INFO)Context->AlgorithmContext;
    Table = Context->Table;
    Keys = Table->Keys;

    ASSERT(!NoFileIo(Table));

    FileWorkId = Item->FileWorkId;
    ASSERT(IsValidFileWorkId(FileWorkId));

    //
    // Resolve the relevant file and event indices and associated pointers.
    // (Note that the close file work type does not use events.)
    //

    FileIndex = FileWorkIdToFileIndex(FileWorkId);
    File = &Table->FirstFile + FileIndex;

    if (!IsCloseFileWorkId(FileWorkId)) {
        EventIndex = FileWorkIdToEventIndex(FileWorkId);
        Event = *(&Context->FirstPreparedEvent + EventIndex);
    } else {
        EventIndex = (ULONG)-1;
        Event = NULL;
    }

    //
    // Set the file ID.
    //

    Item->FileId = FileId = FileWorkIdToFileId(FileWorkId);

    //
    // Skip the same files during prepare, save and close. Complete the
    // callback normally so waiters still receive each file event.
    //

    if (FileId == FileCSourceUnityFileId &&
        (Table->MaskFunctionId != PerfectHashAndMaskFunctionId ||
         !IsGoodPerfectHashHashFunctionId(Table->HashFunctionId))) {
        goto End;
    }

    if (Table->TableCreateFlags.BinaryOnly &&
        FileId != FileTableFileId &&
        FileId != FileTableInfoStreamId) {
        goto End;
    }

    //
    // These generators only implement 32-bit products. Full-width keys
    // use the C implementation (also embedded by the C++ unity file).
    //

    if (Keys->KeySizeInBytes == sizeof(ULONGLONG) &&
        (FileId == FileCudaSourceFileId ||
         FileId == FilePythonFileId ||
         FileId == FilePythonTestFileId ||
         FileId == FileCppHeaderOnlyFileId ||
         FileId == FileCppHeaderOnlyTestFileId ||
         FileId == FileRustCargoTomlFileId ||
         FileId == FileRustLibFileId ||
         FileId == FileRustTestFileId ||
         FileId == FileRustBenchFileId ||
         FileId == FileSystemVerilogFileId ||
         FileId == FileSystemVerilogTestFileId)) {
        goto End;
    }

    //
    // Determine if this is a context file.  Context files get treated
    // differently to normal table output files in that they are only
    // prepared and saved once per context instance.
    //

    ContextFileId = (CONTEXT_FILE_ID)FileId;

    if (!IsValidContextFileId(ContextFileId)) {

        //
        // This is not a context file.
        //

        ContextFileId = ContextFileNullId;

        //
        // Toggle a boolean if this is the Makefile, main.mk, or CMakeLists.txt
        // file; we need this later when creating the path.
        //

        IsMakefileOrMainMkOrCMakeListsTextFile = (
            FileId == FileMakefileFileId        ||
            FileId == FileMakefileMainMkFileId  ||
            FileId == FileCMakeListsTextFileId  ||
            FileId == FileRustCargoTomlFileId
        );

    } else {

        Item->Flags.IsContextFile = IsContextFile = TRUE;

        //
        // Override the table's file pointer with the context's one.
        //

        ContextFileIndex = ContextFileIdToContextFileIndex(ContextFileId);
        File = &Context->FirstFile + ContextFileIndex;

        if (IsPrepareFileWorkId(FileWorkId)) {

            Item->Flags.PrepareOnce = TRUE;

            ContextFile = *File;

            //
            // Context files only get one prepare call.  If ContextFile is not
            // NULL here, it means the file has already been prepared once, so
            // we can jump straight to the end.
            //

            if (ContextFile) {
                goto End;
            }
        }
    }

    Item->FilePointer = File;

    if (!IsCloseFileWorkId(FileWorkId)) {
        Impl = FileCallbacks[FileWorkId];
    } else {
        Impl = NULL;
    }

    if (IsPrepareFileWorkId(FileWorkId)) {

        PCEOF_INIT Eof;
        PTABLE_INFO_ON_DISK TableInfo;
        LARGE_INTEGER EndOfFile;
        ULONG NumberOfResizeEvents;
        ULARGE_INTEGER NumberOfTableElements;
        PPERFECT_HASH_PATH ExistingPath = NULL;
        PCUNICODE_STRING NewExtension = NULL;
        PCUNICODE_STRING NewDirectory = NULL;
        PCUNICODE_STRING NewBaseName = NULL;
        PCUNICODE_STRING NewStreamName = NULL;
        PCUNICODE_STRING AdditionalSuffix = NULL;
        UNICODE_STRING TestBaseName = { 0 };
        WCHAR TestBaseNameBuffer[MAX_PATH];
        PCSTRING TableNameA = NULL;
        USHORT TableNameChars = 0;
        USHORT TestBaseNameChars = 0;
        USHORT NameIndex = 0;

        //
        // SaveTableInfoStreamChm01 publishes a heap copy on Table while
        // other saves are running. The context retains the original
        // dimensions until all file workers have finished.
        //

        TableInfo = &Context->GraphInfoOnDisk->TableInfoOnDisk;
        Eof = &EofInits[FileWorkId];
        NewBaseName = GetFileWorkItemBaseName(FileWorkId);
        NewExtension = GetFileWorkItemExtension(FileWorkId);

        if (IsContextFile) {

            //
            // All context files are rooted within in the context's base
            // output directory.
            //

            NewDirectory = &Context->BaseOutputDirectory->Path->FullPath;

        } else {

            //
            // All table output files are rooted within in the table's output
            // directory.
            //

            NewDirectory = &Table->OutputDirectory->Path->FullPath;

            ASSERT(IsValidUnicodeString(NewDirectory));

            //
            // Initialize variables specific to the file work ID.
            //

            AdditionalSuffix = GetFileWorkItemSuffix(FileWorkId);
            NewStreamName = GetFileWorkItemStreamName(FileWorkId);

            if (FileId == FilePythonTestFileId) {
                TableNameA = &Table->Keys->File->Path->TableNameA;
                if (TableNameA->Length > 0) {
                    TableNameChars = (USHORT)TableNameA->Length;
                    TestBaseNameChars = (USHORT)(5 + TableNameChars);
                    if ((USHORT)(TestBaseNameChars + 1) <=
                        (USHORT)ARRAYSIZE(TestBaseNameBuffer)) {
                        TestBaseName.Buffer = TestBaseNameBuffer;
                        TestBaseName.Length = (
                            TestBaseNameChars * sizeof(WCHAR)
                        );
                        TestBaseName.MaximumLength = (
                            (TestBaseNameChars + 1) * sizeof(WCHAR)
                        );
                        TestBaseNameBuffer[0] = L't';
                        TestBaseNameBuffer[1] = L'e';
                        TestBaseNameBuffer[2] = L's';
                        TestBaseNameBuffer[3] = L't';
                        TestBaseNameBuffer[4] = L'_';
                        for (NameIndex = 0;
                             NameIndex < TableNameChars;
                             NameIndex++) {
                            TestBaseNameBuffer[5 + NameIndex] = (WCHAR)(
                                TableNameA->Buffer[NameIndex]
                            );
                        }
                        TestBaseNameBuffer[TestBaseNameChars] = L'\0';
                        NewBaseName = &TestBaseName;
                    }
                }
            }

            if (IsValidUnicodeString(NewStreamName)) {

                //
                // Windows renames a stream with its owning file. On POSIX,
                // each stream is a separate file and must schedule its own
                // rename when a resize changes the table name.
                //

#ifdef PH_WINDOWS
                Item->Flags.PrepareOnce = TRUE;
#else
                Item->Flags.PrepareOnce = !TableResizeRequiresRename(Table);
#endif

                ASSERT(Eof->Type == EofInitTypeFixed);

                if (Item->Flags.PrepareOnce && *File) {
                    goto End;
                }

                //
                // Streams are dependent upon their "owning" file, which always
                // reside before them.
                //

                DependentEvent = *(
                    &Context->FirstPreparedEvent +
                    (EventIndex - 1)
                );

            } else if (FileRequiresUuid(FileId) && !*File) {

                //
                // Generate a UUID the first time we prepare a VC Project file
                // or VS Solution file.
                //

                Result = RtlCreateUuidString(Rtl, &Item->Uuid);
                if (FAILED(Result)) {
                    goto End;
                }

            }
        }

        TableInfo = &Context->GraphInfoOnDisk->TableInfoOnDisk;
        NumberOfResizeEvents = (ULONG)Context->NumberOfTableResizeEvents;
        NumberOfTableElements.QuadPart = (
            TableInfo->NumberOfTableElements.QuadPart
        );

        //
        // Default size for end-of-file is the system allocation granularity.
        //

        EndOfFile.QuadPart = Context->SystemAllocationGranularity;

        //
        // Initialize the end-of-file based on the relevant file work ID's
        // EOF_INIT structure.
        //

        switch (Eof->Type) {

            case EofInitTypeDefault:
                break;

            case EofInitTypeAssignedSize:
                EndOfFile.QuadPart = (
                    TableInfo->NumberOfTableElements.QuadPart *
                    TableInfo->AssignedElementSizeInBytes
                );
                break;

            case EofInitTypeFixed:
                EndOfFile.QuadPart = Eof->FixedValue;
                break;

            case EofInitTypeNumberOfKeysMultiplier:
                EndOfFile.QuadPart = (
                    (LONGLONG)Keys->NumberOfKeys.QuadPart *
                    Eof->Multiplier
                );
                EndOfFile.QuadPart = max(EndOfFile.QuadPart, 64 * 1024);
                break;

            case EofInitTypeNumberOfTableElementsMultiplier:
                EndOfFile.QuadPart = (
                    NumberOfTableElements.QuadPart *
                    Eof->Multiplier
                );
                // Generated text also has a fixed preamble/body. Tiny tables
                // must not receive only one page for that scaffolding.
                EndOfFile.QuadPart = max(EndOfFile.QuadPart, 64 * 1024);
                break;

            case EofInitTypeNumberOfPages:
                EndOfFile.QuadPart = (
                    (ULONG_PTR)PAGE_SIZE *
                    (ULONG_PTR)Eof->NumberOfPages
                );
                break;

            case EofInitTypeNull:
            case EofInitTypeInvalid:
            default:
                PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
                return;
        }

        //
        // Unity embeds the compiled-table headers and support sources
        // even when a cached size has just four vertices. Both writers
        // also need one byte per character of the original command.
        //

        if (FileId == FileCppSourceUnityFileId) {
            EndOfFile.QuadPart = max(EndOfFile.QuadPart, 256 * 1024);
        }
        if (FileId == FileCHeaderFileId || FileId == FileCppSourceUnityFileId) {
            EndOfFile.QuadPart += (LONGLONG)wcslen(Context->CommandLineW);
        }

        //
        // We create the path differently depending on whether or not it's
        // a context file (rooted in the context's base output directory) or
        // a table file (rooted in the table's output directory).  E.g.
        //
        //  Context's base output directory:
        //
        //      C:\Temp\output
        //
        //  Table's base output directory:
        //
        //      C:\Temp\output\KernelBase_2415_8192_Chm01_MultiplyShiftR_And
        //

        if (IsContextFile) {

            //
            // Create a new path instance.
            //

            Result = Context->Vtbl->CreateInstance(Context,
                                                   NULL,
                                                   &IID_PERFECT_HASH_PATH,
                                                   (PVOID *)&Path);

            if (FAILED(Result)) {
                PH_ERROR(PerfectHashTableCreateInstance, Result);
                goto End;
            }

            //
            // Create the underlying path.
            //

            ExistingPath = Context->BaseOutputDirectory->Path;

            Result = Path->Vtbl->Create(Path,
                                        ExistingPath,   // ExistingPath
                                        NewDirectory,   // NewDirectory
                                        NULL,           // DirectorySuffix
                                        NewBaseName,    // NewBaseName
                                        NULL,           // BaseNameSuffix
                                        NewExtension,   // NewExtension
                                        NULL,           // NewStreamName
                                        NULL,           // Parts
                                        NULL);          // Reserved

            if (FAILED(Result)) {
                PH_ERROR(PerfectHashPathCreate, Result);
                goto End;
            }

        } else if (IsMakefileOrMainMkOrCMakeListsTextFile) {

            //
            // The Makefile and main.mk files are special as they're the only
            // files rooted in the table's output directory that don't have the
            // usual algo/hash/mask suffix appended to them; they need to be
            // named "Makefile" and "main.mk".  As with the context file logic
            // above, we handle this requirement by creating the path manually
            // instead of using PerfectHashTableCreatePath().
            //
            // Update: this also applies to CMakeLists.txt files.
            //

            //
            // Create a new path instance.
            //

            Result = Context->Vtbl->CreateInstance(Context,
                                                   NULL,
                                                   &IID_PERFECT_HASH_PATH,
                                                   (PVOID *)&Path);

            if (FAILED(Result)) {
                PH_ERROR(PerfectHashTableCreateInstance, Result);
                goto End;
            }

            //
            // Create the underlying path.
            //

            //
            // N.B. The ExistingPath parameter for PerfectHashPathCreate() is
            //      mandatory (and must be a valid path).  We have two choices
            //      here: we can use either the keys file path or the context's
            //      base output directory.  It doesn't matter which one, as the
            //      underlying path isn't used (because we supply overrides for
            //      NewDirectory, NewBaseName and NewExtension).
            //

            ExistingPath = Context->BaseOutputDirectory->Path;

            Result = Path->Vtbl->Create(Path,
                                        ExistingPath,   // ExistingPath
                                        NewDirectory,   // NewDirectory
                                        NULL,           // DirectorySuffix
                                        NewBaseName,    // NewBaseName
                                        NULL,           // BaseNameSuffix
                                        NewExtension,   // NewExtension
                                        NULL,           // NewStreamName
                                        NULL,           // Parts
                                        NULL);          // Reserved

            if (FAILED(Result)) {
                PH_ERROR(PerfectHashPathCreate, Result);
                goto End;
            }

        } else {

            //
            // This is a normal table file.
            //

            ExistingPath = Table->Keys->File->Path;

            Result = PerfectHashTableCreatePath(Table,
                                                ExistingPath,
                                                &NumberOfResizeEvents,
                                                &NumberOfTableElements,
                                                Table->AlgorithmId,
                                                Table->HashFunctionId,
                                                Table->MaskFunctionId,
                                                NewDirectory,
                                                NewBaseName,
                                                AdditionalSuffix,
                                                NewExtension,
                                                NewStreamName,
                                                &Path,
                                                NULL);


            if (FAILED(Result)) {
                PH_ERROR(PerfectHashTableCreatePath, Result);
                goto End;
            }

        }

        //
        // Sanity check we're indicating success at this point.
        //

        if (FAILED(Result)) {
            PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
        }

        Result = PrepareFileChm01(Table,
                                  Item,
                                  Path,
                                  &EndOfFile,
                                  DependentEvent);

        if (FAILED(Result)) {
            PH_ERROR(PrepareFileChm01, Result);
            goto End;
        }

        if (Impl) {
            Result = Impl(Context, Item);
            if (FAILED(Result)) {

                //
                // Nothing needs doing here.  The Result will bubble back up
                // via the normal mechanisms.
                //

                NOTHING;
            }
        }

    } else if (IsSaveFileWorkId(FileWorkId)) {

        ULONG WaitResult;

        //
        // All save events are dependent on their previous prepare events.
        //

        DependentEventIndex = FileWorkIdToDependentEventIndex(FileWorkId);
        DependentEvent = *(&Context->FirstPreparedEvent + DependentEventIndex);

        WaitResult = WaitForSingleObject(DependentEvent, INFINITE);
        if (WaitResult != WAIT_OBJECT_0) {
            SYS_ERROR(WaitForSingleObject);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto End;
        }

        //
        // If the file hasn't been set at this point, the prepare routine
        // was not successful.  We use E_UNEXPECTED as the error code here
        // as we just need *something* to be set when End: is jumped to in
        // order for the interlocked increment of the error count to occur.
        // The parent Chm01.c routine will adjust this to the proper error
        // code as necessary.
        //

        if (!*File) {
            Result = E_UNEXPECTED;
            goto End;
        }

        if (Impl) {
            Result = Impl(Context, Item);
            if (FAILED(Result)) {
                goto End;
            }
        }

        //
        // Unmap the file (which has the effect of flushing the file buffers),
        // but don't close it.  We do this here, as part of the save file work,
        // in order to reduce the amount of work each file's Close() routine
        // has to do when the close work items are submitted in parallel.
        //

        Result = UnmapFileChm01(Table, Item);
        if (FAILED(Result)) {

            //
            // Nothing needs doing here.  The Result will bubble back up
            // via the normal mechanisms.
            //

            NOTHING;
        }

    } else {

        //
        // Invariant check: our file work ID should be of type 'Close' here.
        //

        if (!IsCloseFileWorkId(FileWorkId)) {
            PH_RAISE(PH_E_INVARIANT_CHECK_FAILED);
        }

        //
        // During rollback a failure may have prevented file preparation.
        // An absent file needs no cleanup and must not mask that failure.
        //

        if (!*File) {
            if (!Item->EndOfFile || Item->EndOfFile->QuadPart != 0) {
                Result = E_UNEXPECTED;
            }
            goto End;
        }

        Result = CloseFileChm01(Table, Item);
        if (FAILED(Result)) {

            //
            // Nothing needs doing here.  The Result will bubble back up
            // via the normal mechanisms.
            //

            NOTHING;
        }

    }

    //
    // Intentional follow-on to End.
    //

End:

    RELEASE(Path);

    //
    // If the item's UUID string buffer is non-NULL here, the downstream routine
    // did not successfully take ownership of it, and thus, we're responsbile
    // for freeing it.
    //

    if (Item->Uuid.Buffer) {
        HRESULT CleanupResult;
        ASSERT(FileRequiresUuid(FileId));
        if (File && *File) {
            ASSERT((*File)->Uuid.Buffer == NULL);
        }
        CleanupResult = RtlFreeUuidString(Rtl, &Item->Uuid);
        if (FAILED(CleanupResult) && SUCCEEDED(Result)) {
            Result = CleanupResult;
        }
    }

    Item->LastResult = Result;

    if (FAILED(Result)) {
        InterlockedIncrement(&Item->NumberOfErrors);
        Item->LastError = GetLastError();
    }

    //
    // Register the relevant event to be set when this threadpool callback
    // returns, then return.
    //


    if (Event) {
#ifdef PH_WINDOWS
        SetEventWhenCallbackReturns(Item->Instance, Event);
#else
        SetEvent(Event);
#endif
    }

    return;
}


PREPARE_FILE PrepareFileChm01;

_Use_decl_annotations_
HRESULT
PrepareFileChm01(
    PPERFECT_HASH_TABLE Table,
    PFILE_WORK_ITEM Item,
    PPERFECT_HASH_PATH Path,
    PLARGE_INTEGER EndOfFile,
    HANDLE DependentEvent
    )
/*++

Routine Description:

    Performs common file preparation work for a given file instance associated
    with a table.  If this is the first call to the function, indicated by a
    NULL value pointed to by the FilePointer argument, then a new file instance
    is created, and a Create() call is issued with the path and mapping size
    parameters.  Otherwise, if it is not NULL, a rename is scheduled for the
    new path name and the mapping size is extended (this involves unmapping the
    existing map, closing the mapping handle, extending the file by setting the
    file pointer and then end-of-file, and then creating a new mapping handle
    and re-mapping the address).

Arguments:

    Table - Supplies a pointer to the table owning the file to be prepared.

    Item - Supplies a pointer to the active file work item associated with
        the preparation.

    Path - Supplies a pointer to the path to use for the file.  If the file
        has already been prepared at least once, this path is scheduled for
        rename.

    EndOfFile - Supplies a pointer to a LARGE_INTEGER that contains the
        desired file size.

    DependentEvent - Optionally supplies a handle to an event that must be
        signaled prior to this routine proceeding.  This is used, for example,
        to wait for the perfect hash table file to be created before creating
        the :Info stream that hangs off it.

Return Value:

    S_OK - File prepared successfully.  Otherwise, an appropriate error code.

--*/
{
    HRESULT Result = S_OK;
    PPERFECT_HASH_FILE File = NULL;
    PPERFECT_HASH_DIRECTORY Directory = NULL;

    //
    // If a dependent event has been provided, wait for this object to become
    // signaled first before proceeding.
    //

    if (IsValidHandle(DependentEvent)) {
        ULONG WaitResult;

        WaitResult = WaitForSingleObject(DependentEvent, INFINITE);
        if (WaitResult != WAIT_OBJECT_0) {
            SYS_ERROR(WaitForSingleObject);
            Result = PH_E_SYSTEM_CALL_FAILED;
            goto Error;
        }
    }

    //
    // Dereference the file pointer provided by the caller.  If NULL, this
    // is the first preparation request for the given file instance.  Otherwise,
    // a table resize event has occurred, which means a file rename needs to be
    // scheduled (as we include the number of table elements in the file name),
    // and the mapping size needs to be extended (as a larger table size means
    // larger files are required to capture table data).
    //

    File = *Item->FilePointer;

    if (!File) {

        //
        // File does not exist, so create a new instance, then issue a Create()
        // call with the desired path and mapping size parameters provided by
        // the caller.
        //

        Result = Table->Vtbl->CreateInstance(Table,
                                             NULL,
                                             &IID_PERFECT_HASH_FILE,
                                             (PVOID *)&File);

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashFileCreateInstance, Result);
            goto Error;
        }

        if (!IsContextFileWorkItem(Item)) {

            //
            // Table files always get associated with the table's output
            // directory (i.e. the Create() call coming up will call the
            // directory's AddFile() method if Directory is not NULL).
            //

            Directory = Table->OutputDirectory;
        }

        Result = File->Vtbl->Create(File,
                                    Path,
                                    EndOfFile,
                                    Directory,
                                    NULL);

        if (FAILED(Result)) {
            PH_ERROR(PerfectHashFileCreate, Result);
            RELEASE(File);
            goto Error;
        }

        //
        // Set the file ID and then update the file pointer.
        //

        File->FileId = Item->FileId;
        *Item->FilePointer = File;

        if (!FileRequiresUuid(File->FileId)) {

            //
            // No UUID string buffer should be set if the file hasn't been
            // marked as requiring a UUID.
            //

            ASSERT(Item->Uuid.Buffer == NULL);

        } else {

            //
            // Verify the Item->Uuid string has been filled out.
            //

            if (!IsValidUuidString(&Item->Uuid)) {
                Result = PH_E_INVARIANT_CHECK_FAILED;
                PH_ERROR(PrepareFileChm01_VCProjectItemMissingUuid, Result);
                goto Error;
            }

            //
            // Copy the details over to the file instance, which will now "own"
            // the underlying UUID string buffer (this is freed in the file's
            // rundown routine), and zero the Item->Uuid representation.
            //

            CopyInline(&File->Uuid, &Item->Uuid, sizeof(File->Uuid));
            ZeroStructInline(Item->Uuid);
        }

    } else {

        //
        // The file already exists.
        //

        //
        // Invariant check: context files should only be prepared once.
        //

        if (IsContextFileWorkItem(Item)) {
            Result = PH_E_CONTEXT_FILE_ALREADY_PREPARED;
            PH_ERROR(PrepareFileChm01, Result);
            goto Error;
        }

        //
        // Invariant check: no UUID should be set.
        //

        if (Item->Uuid.Buffer) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(PrepareFileChm01_ItemUuidBufferNotNull, Result);
            goto Error;
        }

        //
        // Invariant check: File->FileId should already be set, and it should
        // match the file ID specified in Item.
        //

        if (!IsValidFileId(File->FileId)) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(PrepareFileChm01_SaveFile_InvalidFileId, Result);
            goto Error;
        }

        if (File->FileId != Item->FileId) {
            Result = PH_E_INVARIANT_CHECK_FAILED;
            PH_ERROR(PrepareFileChm01_SaveFile_FileIdMismatch, Result);
            goto Error;
        }

        //
        // Fixed names such as CMakeLists.txt move with their directory.
        // Re-run their prepare callbacks to pick up the new table name.
        //

        if (TableResizeRequiresRename(Table) &&
            !Table->Rtl->RtlEqualUnicodeString(&File->Path->FullPath,
                                               &Path->FullPath,
                                               PH_PATH_CASE_INSENSITIVE)) {
            Result = File->Vtbl->ScheduleRename(File, Path);
            if (FAILED(Result)) {
                PH_ERROR(PerfectHashFileScheduleRename, Result);
                goto Error;
            }
        }

        //
        // If the existing mapping size differs from the desired size, extend
        // the file accordingly.
        //

        if (File->FileInfo.EndOfFile.QuadPart < EndOfFile->QuadPart) {
            AcquirePerfectHashFileLockExclusive(File);
            Result = File->Vtbl->Extend(File, EndOfFile);
            ReleasePerfectHashFileLockExclusive(File);
            if (FAILED(Result)) {
                PH_ERROR(PerfectHashFileExtend, Result);
                goto Error;
            }
        }

    }

    //
    // We're done, finish up.
    //

    goto End;

Error:

    if (Result == S_OK) {
        Result = E_UNEXPECTED;
    }

    //
    // Intentional follow-on to End.
    //

End:

    return Result;
}

UNMAP_FILE UnmapFileChm01;

_Use_decl_annotations_
HRESULT
UnmapFileChm01(
    PPERFECT_HASH_TABLE Table,
    PFILE_WORK_ITEM Item
    )
/*++

Routine Description:

    Unmaps a file instance associated with a table.

Arguments:

    Table - Supplies a pointer to the table owning the file to be unmapped.

    Item - Supplies a pointer to the file work item for this unmap action.

Return Value:

    S_OK - File unmapped successfully.  Otherwise, an appropriate error code.

--*/
{
    HRESULT Result = S_OK;
    PPERFECT_HASH_FILE File;

    UNREFERENCED_PARAMETER(Table);

    File = *Item->FilePointer;

    //
    // Unmap the file if it's either a) not a context file, or b) if it is a
    // context file, only if it hasn't already been unmapped.
    //

    if (!IsContextFileWorkItem(Item) || !IsFileUnmapped(File)) {
        Result = File->Vtbl->Unmap(File);
        if (FAILED(Result)) {
            PH_ERROR(UnmapFileChm01, Result);
        }
    }

    return Result;
}

CLOSE_FILE CloseFileChm01;

_Use_decl_annotations_
HRESULT
CloseFileChm01(
    PPERFECT_HASH_TABLE Table,
    PFILE_WORK_ITEM Item
    )
/*++

Routine Description:

    Closes a file instance associated with a table.

    N.B.  If an error has occurred, Item->EndOfFile will point to a
          LARGE_INTEGER with value 0, which informs the file's Close()
          machinery to delete the file.  (Otherwise, the file will be
          truncated based on the value of File->NumberOfBytesWritten.)

Arguments:

    Table - Supplies a pointer to the table owning the file to be closed.

    Item - Supplies a pointer to the file work item for this close action.

Return Value:

    S_OK - File closed successfully.  Otherwise, an appropriate error code.

--*/
{
    HRESULT Result = S_OK;
    PPERFECT_HASH_FILE File;

    UNREFERENCED_PARAMETER(Table);

    File = *Item->FilePointer;

    //
    // Close the file if it's either a) not a context file, or b) if it is a
    // context file, only if it hasn't already been closed.
    //

    if (!IsContextFileWorkItem(Item) || !IsFileClosed(File)) {
        Result = File->Vtbl->Close(File, Item->EndOfFile);
        if (FAILED(Result)) {
            PH_ERROR(CloseFileChm01, Result);
        }
        if (IsContextFileWorkItem(Item) && IsFileClosed(File) &&
            Item->EndOfFile && Item->EndOfFile->QuadPart == 0) {
            // Discard uncommitted shared files even if deletion failed after
            // closing the handle. Preserve the close error for the caller.
            // Previously committed files never enter this branch.
            if (File->ParentDirectory) {
                HRESULT RemoveResult;
                RemoveResult = File->ParentDirectory->Vtbl->RemoveFile(
                    File->ParentDirectory, File
                );
                if (FAILED(RemoveResult)) {
                    PH_ERROR(PerfectHashDirectoryRemoveFile, RemoveResult);
                    return FAILED(Result) ? Result : RemoveResult;
                }
            }
            *Item->FilePointer = NULL;
            RELEASE(File);
        }
    }

    return Result;
}


// vim:set ts=8 sw=4 sts=4 tw=80 expandtab                                     :
