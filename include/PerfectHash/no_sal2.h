/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    no_sal2.h

Abstract:

    Provide empty definitions for the annotations used by PerfectHash and
    its generated tables when a compiler lacks SAL support.  Keep any
    definitions that the toolchain has already supplied.

--*/

#ifndef PERFECT_HASH_NO_SAL2_H
#define PERFECT_HASH_NO_SAL2_H

//
// Function contracts.
//

#ifndef _Always_
#define _Always_(Annotation)
#endif
#ifndef _Analysis_noreturn_
#define _Analysis_noreturn_
#endif
#ifndef _At_
#define _At_(Expression, Annotation)
#endif
#ifndef _Check_return_
#define _Check_return_
#endif
#ifndef _Check_return_opt_
#define _Check_return_opt_
#endif
#ifndef _Must_inspect_result_
#define _Must_inspect_result_
#endif
#ifndef _Post_equals_last_error_
#define _Post_equals_last_error_
#endif
#ifndef _Post_invalid_
#define _Post_invalid_
#endif
#ifndef _Post_ptr_invalid_
#define _Post_ptr_invalid_
#endif
#ifndef _Post_satisfies_
#define _Post_satisfies_(Predicate)
#endif
#ifndef _Post_writable_byte_size_
#define _Post_writable_byte_size_(Bytes)
#endif
#ifndef _Post_z_
#define _Post_z_
#endif
#ifndef _Pre_
#define _Pre_
#endif
#ifndef _Pre_notnull_
#define _Pre_notnull_
#endif
#ifndef _Pre_satisfies_
#define _Pre_satisfies_(Predicate)
#endif
#ifndef _Ret_
#define _Ret_
#endif
#ifndef _Ret_maybenull_
#define _Ret_maybenull_
#endif
#ifndef _Ret_notnull_
#define _Ret_notnull_
#endif
#ifndef _Ret_reallocated_bytes_
#define _Ret_reallocated_bytes_(Address, Size)
#endif
#ifndef _Return_type_success_
#define _Return_type_success_(Predicate)
#endif
#ifndef _Success_
#define _Success_(Predicate)
#endif
#ifndef _Use_decl_annotations_
#define _Use_decl_annotations_
#endif
#ifndef _When_
#define _When_(Predicate, Annotation)
#endif

//
// Parameters and buffers.
//

#ifndef _COM_Outptr_
#define _COM_Outptr_
#endif
#ifndef _Frees_ptr_opt_
#define _Frees_ptr_opt_
#endif
#ifndef _In_
#define _In_
#endif
#ifndef _In_count_
#define _In_count_(Count)
#endif
#ifndef _In_opt_
#define _In_opt_
#endif
#ifndef _In_range_
#define _In_range_(Minimum, Maximum)
#endif
#ifndef _In_opt_z_
#define _In_opt_z_
#endif
#ifndef _In_reads_
#define _In_reads_(Count)
#endif
#ifndef _In_reads_bytes_
#define _In_reads_bytes_(Bytes)
#endif
#ifndef _In_reads_bytes_opt_
#define _In_reads_bytes_opt_(Bytes)
#endif
#ifndef _In_reads_opt_
#define _In_reads_opt_(Count)
#endif
#ifndef _In_z_
#define _In_z_
#endif
#ifndef _Inout_
#define _Inout_
#endif
#ifndef _Inout_opt_
#define _Inout_opt_
#endif
#ifndef _Inout_updates_
#define _Inout_updates_(Count)
#endif
#ifndef _Inout_updates_opt_
#define _Inout_updates_opt_(Count)
#endif
#ifndef _Inout_updates_bytes_
#define _Inout_updates_bytes_(Bytes)
#endif
#ifndef _Out_
#define _Out_
#endif
#ifndef _Out_opt_
#define _Out_opt_
#endif
#ifndef _Out_writes_
#define _Out_writes_(Count)
#endif
#ifndef _Out_writes_bytes_
#define _Out_writes_bytes_(Bytes)
#endif
#ifndef _Out_writes_bytes_all_
#define _Out_writes_bytes_all_(Bytes)
#endif
#ifndef _Out_writes_bytes_opt_
#define _Out_writes_bytes_opt_(Bytes)
#endif
#ifndef _Out_writes_bytes_to_
#define _Out_writes_bytes_to_(Capacity, Written)
#endif
#ifndef _Out_writes_bytes_to_opt_
#define _Out_writes_bytes_to_opt_(Capacity, Written)
#endif
#ifndef _Out_writes_opt_
#define _Out_writes_opt_(Count)
#endif
#ifndef _Out_writes_to_
#define _Out_writes_to_(Capacity, Written)
#endif
#ifndef _Out_writes_to_opt_
#define _Out_writes_to_opt_(Capacity, Written)
#endif
#ifndef _Out_writes_z_
#define _Out_writes_z_(Count)
#endif
#ifndef _Outptr_
#define _Outptr_
#endif
#ifndef _Outptr_opt_result_maybenull_
#define _Outptr_opt_result_maybenull_
#endif
#ifndef _Outptr_result_maybenull_
#define _Outptr_result_maybenull_
#endif
#ifndef _Outptr_result_nullonfailure_
#define _Outptr_result_nullonfailure_
#endif
#ifndef _Outptr_result_z_
#define _Outptr_result_z_
#endif
#ifndef _Printf_format_string_
#define _Printf_format_string_
#endif
#ifndef _Readable_elements_
#define _Readable_elements_(Count)
#endif
#ifndef _Reserved_
#define _Reserved_
#endif
#ifndef _Writable_elements_
#define _Writable_elements_(Count)
#endif
#ifndef __drv_aliasesMem
#define __drv_aliasesMem
#endif
#ifndef __drv_freesMem
#define __drv_freesMem(Memory)
#endif

//
// Types and fields.
//

#ifndef _Enum_is_bitflag_
#define _Enum_is_bitflag_
#endif
#ifndef _Field_range_
#define _Field_range_(Minimum, Maximum)
#endif
#ifndef _Field_size_
#define _Field_size_(Count)
#endif
#ifndef _Field_size_full_
#define _Field_size_full_(Count)
#endif
#ifndef _Field_size_part_
#define _Field_size_part_(Capacity, Initialized)
#endif
#ifndef _Field_z_
#define _Field_z_
#endif
#ifndef _Null_terminated_
#define _Null_terminated_
#endif
#ifndef _Struct_size_bytes_
#define _Struct_size_bytes_(Bytes)
#endif

//
// Synchronization.
//

#ifndef _Acquires_exclusive_lock_
#define _Acquires_exclusive_lock_(Lock)
#endif
#ifndef _Acquires_shared_lock_
#define _Acquires_shared_lock_(Lock)
#endif
#ifndef _Benign_race_begin_
#define _Benign_race_begin_
#endif
#ifndef _Benign_race_end_
#define _Benign_race_end_
#endif
#ifndef _Guarded_by_
#define _Guarded_by_(Lock)
#endif
#ifndef _Interlocked_operand_
#define _Interlocked_operand_
#endif
#ifndef _No_competing_thread_begin_
#define _No_competing_thread_begin_
#endif
#ifndef _No_competing_thread_end_
#define _No_competing_thread_end_
#endif
#ifndef _Releases_exclusive_lock_
#define _Releases_exclusive_lock_(Lock)
#endif
#ifndef _Releases_shared_lock_
#define _Releases_shared_lock_(Lock)
#endif
#ifndef _Requires_exclusive_lock_held_
#define _Requires_exclusive_lock_held_(Lock)
#endif
#ifndef _Requires_lock_not_held_
#define _Requires_lock_not_held_(Lock)
#endif

//
// Analysis statements.
//

#ifndef _Analysis_assume_
#define _Analysis_assume_(Predicate) ((void)0)
#endif

#endif // PERFECT_HASH_NO_SAL2_H
