
#ifndef CPH_INDEX_ONLY

DECLARE_LOOKUP_ROUTINE()
{
    CPHINDEX Index;

    Index = INDEX_ROUTINE(Key);
    return TABLE_VALUES[Index];
}

DECLARE_INSERT_ROUTINE()
{
    CPHINDEX Index;
    CPHVALUE Previous;

    Index = INDEX_ROUTINE(Key);
    Previous = TABLE_VALUES[Index];
    TABLE_VALUES[Index] = Value;
    return Previous;
}

DECLARE_DELETE_ROUTINE()
{
    CPHINDEX Index;
    CPHVALUE Previous;

    Index = INDEX_ROUTINE(Key);
    Previous = TABLE_VALUES[Index];
    TABLE_VALUES[Index] = 0;
    return Previous;
}

DECLARE_INTERLOCKED_INCREMENT_ROUTINE()
{
    CPHINDEX Index;
    CPHVALUE New;

    Index = INDEX_ROUTINE(Key);
#ifdef _WIN32
    if (sizeof(CPHVALUE) == sizeof(ULONGLONG)) {
        New = (CPHVALUE)_InterlockedIncrement64(
            (volatile LONGLONG *)&TABLE_VALUES[Index]
        );
    } else {
        New = (CPHVALUE)_InterlockedIncrement(
            (volatile LONG *)&TABLE_VALUES[Index]
        );
    }
#else
    New = __sync_add_and_fetch(&TABLE_VALUES[Index], 1);
#endif
    return New;
}

#endif // CPH_INDEX_ONLY

#ifdef CPH_HAS_KEYS
DECLARE_INDEX_BSEARCH_ROUTINE()
{
#ifdef CPH_KEY_ORDER_UNVERIFIED
    CPHINDEX Index;

    //
    // Binary search requires sorted keys.  Use the assigned rank and check
    // the original key when the input order was preserved or unchecked.
    //

    Index = INDEX_ROUTINE(Key);
    if (Index < NUMBER_OF_KEYS && KEYS[Index] == Key) {
        return Index;
    }
#else
    CPHINDEX Low;
    CPHINDEX High;
    CPHINDEX Middle;
    CPHKEY Value;

    Low = 0;
    High = NUMBER_OF_KEYS;
    while (Low < High) {
        Middle = Low + ((High - Low) >> 1);
        Value = KEYS[Middle];
        if (Value == Key) {
            return Middle;
        } else if (Value < Key) {
            Low = Middle + 1;
        } else {
            High = Middle;
        }
    }
#endif

    return (CPHINDEX)-1;
}
#endif
