#include "stdafx.h"
#include <stdio.h>
#include <string.h>

static GRAPH Graph;
static PERFECT_HASH_CONTEXT Context;
static PERFECT_HASH_TABLE Table;

int main(void)
{
#ifdef PH_HAS_ARM64_NEON
    const PERFECT_HASH_HASH_FUNCTION_ID Hashes[] = {
        PerfectHashHashMulshrolate2RXFunctionId,
        PerfectHashHashMulshrolate4RXFunctionId,
        PerfectHashHashXorShiftMultiplyRXFunctionId,
        PerfectHashHashMultiplyXorShiftMultiplyRXFunctionId,
    };
    KEY Keys[] = {1, 3, 5, 7, 0x80002003, 11, 13, 15, 0xF0014001};
    VERTEX_PAIR Scalar[ARRAYSIZE(Keys)], Output[ARRAYSIZE(Keys)];
    VERTEX_PAIR Expected[ARRAYSIZE(Keys)];
    ULONG Count = ARRAYSIZE(Keys);
    ULONG Hash;
    ULONG Bits;
    ULONG Edge;
    KEY Saved;
    SIZE_T PairSize;
    HRESULT Result;

    if (!GraphHasNeon()) {
        return 77;
    }
    Graph.Context = &Context;
    Context.Table = &Table;
    QueryPerformanceFrequency(&Context.Frequency);
    // Chosen so key 1 produces > 0xffff vertices in 32-bit mode across the
    // full curated 3-seed and 5-seed hash sets.
    Graph.Seed1 = 0xe7dd8da3;
    Graph.Seed2 = 0xa1be901b;
    Graph.Seed4 = 0xd445a349;
    Graph.Seed5 = 0x85bc199d;

    for (Hash = 0; Hash < ARRAYSIZE(Hashes); Hash++) {
        Table.HashFunctionId = Hashes[Hash];
        Graph.NumberOfSeeds = HashRoutineNumberOfSeeds[Table.HashFunctionId];
        for (Bits = 16; Bits <= 32; Bits += 16) {
            Graph.Flags.UsingAssigned16 = (Bits == 16);
            Table.HashMask = (Bits == 16 ? 0xffff : 0x1ffff);
            // Rotate 31 and 13, then retain 16 or 17 bits per vertex.
            Graph.Seed3 = (Bits == 16 ? 0x000d1f10 : 0x000d1f0f);
            PairSize = (Bits == 16 ? sizeof(VERTEX16_PAIR) : sizeof(VERTEX_PAIR));
            memset(Scalar, 0x9d, sizeof(Scalar));
            Graph.VertexPairs = Scalar;
            Result = (Bits == 16 ? GraphHashKeys16 : GraphHashKeys)(
                &Graph, Count, Keys);
            if (Result != S_OK) {
                fprintf(stderr, "Scalar fixture failed for hash %u, %u bits\n",
                        (unsigned)Table.HashFunctionId, (unsigned)Bits);
                return 1;
            }
            if (Bits == 32 && (Scalar[0].Vertex1 <= 0xffff || Scalar[0].Vertex2 <= 0xffff)) {
                fprintf(stderr, "Expected two 17-bit vertices at the first edge for hash %u\n",
                        (unsigned)Table.HashFunctionId);
                return 1;
            }

            // First verify full-vector + tail NEON hashing succeeds with no
            // spurious collision and matches scalar vertex pairs byte-for-byte.
            memset(Output, 0x9d, sizeof(Output));
            Graph.VertexPairs = Output;
            Graph.Flags.UsedNeonHashFunction = FALSE;
            Result = GraphHashKeys_NEON(&Graph, Count, Keys);
            if (Result != S_OK ||
                !Graph.Flags.UsedNeonHashFunction ||
                memcmp(Scalar, Output, sizeof(Output)) != 0) {
                fprintf(stderr, "No-collision NEON parity mismatch: hash %u, %u bits (hr=0x%08x)\n",
                        (unsigned)Table.HashFunctionId, (unsigned)Bits, (unsigned)Result);
                return 1;
            }

            // Complete one vector, then collide at each lane of the next vector
            // and in the scalar tail. Zero hashes to a self-edge for every seed.
            for (Edge = 4; Edge < Count; Edge++) {
                Saved = Keys[Edge];
                Keys[Edge] = 0;
                memset(Expected, 0x9d, sizeof(Expected));
                memcpy(Expected, Scalar, Edge * PairSize);
                memset(Output, 0x9d, sizeof(Output));
                Graph.VertexPairs = Output;
                Graph.Flags.UsedNeonHashFunction = FALSE;
                Result = GraphHashKeys_NEON(&Graph, Count, Keys);
                Keys[Edge] = Saved;
                if (Result != PH_E_GRAPH_VERTEX_COLLISION_FAILURE ||
                    !Graph.Flags.UsedNeonHashFunction ||
                    memcmp(Expected, Output, sizeof(Output)) != 0) {
                    fprintf(stderr, "Collision prefix mismatch: hash %u, %u bits, edge %u\n",
                            (unsigned)Table.HashFunctionId, (unsigned)Bits, (unsigned)Edge);
                    return 1;
                }
            }
        }
    }
    return 0;
#else
    return 77;
#endif
}
