/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    AlgebraicRot31StressTest.cpp

Abstract:

    Concurrency checker for the lock-free affine union-find in
    AlgebraicRot31.h.  It compiles the same protocol as the CPU and CUDA
    solvers, with every load and compare-and-swap routed through a hook.

    Two engines drive the protocol.

    The schedule engine runs each worker as a coroutine and switches at
    every memory operation.  A seeded scheduler picks the next worker, so
    each interleaving is exact and reproducible.  Four policies cover fine
    and coarse interleavings: uniform, sticky, priority with change points
    and round-robin with a random quantum.

    The thread engine runs real threads against real atomics.  Workers
    start from a spinning barrier and inject random pauses at each hook.

    Every graph is solved independently by a sequential oracle that uses
    plain modular arithmetic and a breadth-first walk.  A run passes when

      - the concurrent verdict matches the oracle,
      - a solvable graph yields exactly the oracle's table,
      - every edge equation holds over that table,
      - ordinal targets come back as a permutation,
      - the links form a forest with one link per vertex outside the
        roots, an open root is the only root of its component, and every
        stored word is consistent with the table.

    Graph generators mix random sparse graphs with adversarial shapes:
    stars, chains, dense graphs, planted solutions with many cycles,
    parallel edges and cycle clusters joined by bridges.

    --inject-bug replaces the compare-and-swap with a torn read-then-write.
    The run then succeeds only if the checker reports failures.

--*/

#include <PerfectHash/PerfectHashAlgebraic.h>

#include <ucontext.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace {

const uint64_t Modulus = PH_ALGEBRAIC_MERSENNE31;

//
// A small generator.  Each engine and each worker owns one.
//

struct RANDOM {
    uint64_t State;

    explicit RANDOM(uint64_t Seed) : State(Seed) {}

    uint64_t
    Next()
    {
        State += 0x9e3779b97f4a7c15ull;
        return PhAlgebraicMix64(State, 0);
    }

    uint32_t
    Below(uint32_t Bound)
    {
        return (uint32_t)((Next() >> 32) * Bound >> 32);
    }
};

//
// Hook state.  Exactly one engine is active at a time.
//

enum ENGINE {
    EngineNone,
    EngineSchedule,
    EngineThreads
};

ENGINE ActiveEngine = EngineNone;
bool InjectBug = false;
thread_local RANDOM *PauseRandom = nullptr;
std::atomic<uint64_t> FailedSwapCount{0};

//
// A correct run needs a bounded number of memory operations.  A parent
// cycle or a livelock would spin forever, so each phase gets a generous
// budget.  Exhausting it unwinds every worker and fails the run.
//

struct BUDGET_EXCEEDED {};

thread_local uint64_t OperationsLeft = UINT64_MAX;
std::atomic<bool> BudgetExceeded{false};

void
ScheduleYield();

inline
void
HookPoint()
{
    if (OperationsLeft == 0 ||
        BudgetExceeded.load(std::memory_order_relaxed)) {
        BudgetExceeded.store(true, std::memory_order_relaxed);
        throw BUDGET_EXCEEDED();
    }
    OperationsLeft--;

    if (ActiveEngine == EngineSchedule) {
        ScheduleYield();
    } else if (ActiveEngine == EngineThreads && PauseRandom != nullptr) {
        uint32_t Draw = PauseRandom->Below(64);

        if (Draw == 0) {
            std::this_thread::yield();
        } else if (Draw < 8) {
            for (volatile uint32_t Spin = 0; Spin < Draw * 16; ) {
                Spin = Spin + 1;
            }
        }
    }
}

//
// The protocol reaches its words through these hooks.  Each yields to the
// scheduler, then performs the relaxed atomic operation that the protocol
// header supplies to every concurrent user.  They are defined after the
// header for that reason.
//

inline uint64_t HookLoad64(uint64_t *Address);
inline uint64_t HookCas64(uint64_t *Address,
                          uint64_t Expected,
                          uint64_t Desired);

} // namespace

#define PH_ROT31_INLINE static inline
#define PH_ROT31_LOAD64(Address) HookLoad64(Address)
#define PH_ROT31_CAS64(Address, Old, New) HookCas64((Address), (Old), (New))
#include "AlgebraicRot31.h"

namespace {

inline
uint64_t
HookLoad64(uint64_t *Address)
{
    HookPoint();
    return PH_ROT31_ATOMIC_LOAD64(Address);
}

inline
uint64_t
HookCas64(uint64_t *Address, uint64_t Expected, uint64_t Desired)
{
    uint64_t Observed = Expected;

    HookPoint();

    if (InjectBug) {

        //
        // A torn swap.  Another worker can run between the read and the
        // write, so two swaps of one word can both appear to succeed.
        //

        Observed = __atomic_load_n(Address, __ATOMIC_SEQ_CST);
        if (Observed == Expected) {
            HookPoint();
            __atomic_store_n(Address, Desired, __ATOMIC_SEQ_CST);
        }
    } else {
        Observed = PH_ROT31_ATOMIC_CAS64(Address, Expected, Desired);
    }

    if (Observed != Expected) {
        FailedSwapCount.fetch_add(1, std::memory_order_relaxed);
    }

    return Observed;
}

struct EDGE {
    uint32_t Vertex1;
    uint32_t Vertex2;
    uint32_t Rotation;
    uint32_t Target;
};

struct GRAPH {
    uint32_t Vertices;
    std::vector<EDGE> Edges;
    bool OrdinalTargets;
    const char *Shape;
};

//
// Plain modular arithmetic for the oracle.  It shares nothing with the
// protocol's rotations, folds or inverse table.
//

uint64_t
PowerMod(uint64_t Base, uint64_t Exponent)
{
    uint64_t Result = 1;

    Base %= Modulus;
    while (Exponent != 0) {
        if (Exponent & 1) {
            Result = Result * Base % Modulus;
        }
        Base = Base * Base % Modulus;
        Exponent >>= 1;
    }

    return Result;
}

struct ORACLE_RESULT {
    bool Solvable;
    uint32_t Components;
    std::vector<uint32_t> Component;
    std::vector<uint32_t> Table;
};

ORACLE_RESULT
SolveWithOracle(const GRAPH &Graph)
/*++

Routine Description:

    Solve a graph one component at a time.  Walk breadth-first from the
    smallest vertex, expressing each vertex as Multiplier * X + Offset in
    the unknown X of that start vertex.  Every edge that closes a cycle
    then yields Coefficient * X = Constant.

Arguments:

    Graph - Supplies the graph.

Return Value:

    Whether a solution exists, the component of each vertex and the
    canonical solution, in which a component without a binding cycle has
    X = 0.

--*/
{
    ORACLE_RESULT Result;
    const uint32_t Vertices = Graph.Vertices;
    std::vector<std::vector<uint32_t>> Incident(Vertices);
    std::vector<uint64_t> Multiplier(Vertices, 0);
    std::vector<uint64_t> Offset(Vertices, 0);
    std::vector<uint32_t> Component(Vertices, UINT32_MAX);
    std::vector<uint8_t> Used(Graph.Edges.size(), 0);
    std::vector<uint32_t> Members;

    Result.Solvable = true;
    Result.Components = 0;
    Result.Table.assign(Vertices, 0);

    for (uint32_t Index = 0; Index < Graph.Edges.size(); Index++) {
        Incident[Graph.Edges[Index].Vertex1].push_back(Index);
        Incident[Graph.Edges[Index].Vertex2].push_back(Index);
    }

    for (uint32_t Start = 0; Start < Vertices; Start++) {
        if (Component[Start] != UINT32_MAX) {
            continue;
        }

        bool Determined = false;
        uint64_t Value = 0;
        std::queue<uint32_t> Queue;

        Members.clear();
        Component[Start] = Result.Components;
        Multiplier[Start] = 1;
        Offset[Start] = 0;
        Queue.push(Start);

        while (!Queue.empty()) {
            uint32_t Vertex = Queue.front();

            Queue.pop();
            Members.push_back(Vertex);

            for (uint32_t Index : Incident[Vertex]) {
                const EDGE &Edge = Graph.Edges[Index];
                const uint64_t Power = PowerMod(2, Edge.Rotation);

                if (Used[Index]) {
                    continue;
                }
                Used[Index] = 1;

                //
                // Power * G[Vertex1] - G[Vertex2] = Target.
                //

                if (Component[Edge.Vertex1] != UINT32_MAX &&
                    Component[Edge.Vertex2] != UINT32_MAX) {
                    uint64_t Coefficient =
                        (Power * Multiplier[Edge.Vertex1] + Modulus -
                         Multiplier[Edge.Vertex2]) % Modulus;
                    uint64_t Constant =
                        (Edge.Target + Offset[Edge.Vertex2] + Modulus -
                         Power * Offset[Edge.Vertex1] % Modulus) % Modulus;

                    if (Coefficient == 0) {
                        if (Constant != 0) {
                            Result.Solvable = false;
                        }
                    } else {
                        uint64_t Solved = Constant *
                            PowerMod(Coefficient, Modulus - 2) % Modulus;

                        if (Determined && Solved != Value) {
                            Result.Solvable = false;
                        }
                        Determined = true;
                        Value = Solved;
                    }
                } else if (Component[Edge.Vertex2] == UINT32_MAX) {
                    Multiplier[Edge.Vertex2] =
                        Power * Multiplier[Edge.Vertex1] % Modulus;
                    Offset[Edge.Vertex2] =
                        (Power * Offset[Edge.Vertex1] + Modulus -
                         Edge.Target) % Modulus;
                    Component[Edge.Vertex2] = Result.Components;
                    Queue.push(Edge.Vertex2);
                } else {
                    const uint64_t Inverse = PowerMod(Power, Modulus - 2);

                    Multiplier[Edge.Vertex1] =
                        Inverse * Multiplier[Edge.Vertex2] % Modulus;
                    Offset[Edge.Vertex1] =
                        Inverse * ((Offset[Edge.Vertex2] + Edge.Target) %
                                   Modulus) % Modulus;
                    Component[Edge.Vertex1] = Result.Components;
                    Queue.push(Edge.Vertex1);
                }
            }
        }

        for (uint32_t Vertex : Members) {
            Result.Table[Vertex] = (uint32_t)(
                (Multiplier[Vertex] * Value + Offset[Vertex]) % Modulus
            );
        }

        Result.Components++;
    }

    Result.Component = Component;
    return Result;
}

//
// Graph generators.  Vertex1 lies in the first half and Vertex2 in the
// second, as in the bipartite graphs the solvers build.
//

EDGE
RandomEdge(RANDOM &Random, uint32_t Half, uint32_t Ordinal)
{
    EDGE Edge;

    Edge.Vertex1 = Random.Below(Half);
    Edge.Vertex2 = Half + Random.Below(Half);
    Edge.Rotation = 1 + Random.Below(30);
    Edge.Target = Ordinal;
    return Edge;
}

void
PlantSolution(RANDOM &Random, GRAPH &Graph)
{
    std::vector<uint32_t> Values;
    uint32_t Count = 0;

    for (const EDGE &Edge : Graph.Edges) {
        Count = std::max(Count, std::max(Edge.Vertex1, Edge.Vertex2) + 1);
    }

    Values.resize(Count);
    for (uint32_t &Value : Values) {
        Value = Random.Below(PH_ALGEBRAIC_MERSENNE31);
    }

    for (EDGE &Edge : Graph.Edges) {
        uint64_t Left = PowerMod(2, Edge.Rotation) * Values[Edge.Vertex1] %
                        Modulus;

        Edge.Target = (uint32_t)((Left + Modulus - Values[Edge.Vertex2]) %
                                 Modulus);
    }

    Graph.OrdinalTargets = false;
}

GRAPH
MakeGraph(RANDOM &Random, uint32_t MaxEdges)
{
    GRAPH Graph;
    const uint32_t Shape = Random.Below(10);
    uint32_t Count = 1 + Random.Below(MaxEdges);
    uint32_t Half;

    Graph.OrdinalTargets = true;

    switch (Shape) {

    case 0:
    case 1:

        //
        // The production shape.  2.1 vertices per edge.
        //

        Graph.Shape = "sparse";
        Half = std::max<uint32_t>(2, (Count * 21 + 19) / 20);
        for (uint32_t Index = 0; Index < Count; Index++) {
            Graph.Edges.push_back(RandomEdge(Random, Half, Index));
        }
        break;

    case 2:

        //
        // Near the threshold.  Larger components and more cycles.
        //

        Graph.Shape = "critical";
        Half = std::max<uint32_t>(2, Count / 2 + 1);
        for (uint32_t Index = 0; Index < Count; Index++) {
            Graph.Edges.push_back(RandomEdge(Random, Half, Index));
        }
        break;

    case 3:

        //
        // Many cycles with a planted solution.  Exercises agreeing pins.
        //

        Graph.Shape = "planted-dense";
        Half = std::max<uint32_t>(2, Count / 4 + 1);
        for (uint32_t Index = 0; Index < Count; Index++) {
            Graph.Edges.push_back(RandomEdge(Random, Half, Index));
        }
        PlantSolution(Random, Graph);
        break;

    case 4:

        //
        // Every edge shares one vertex.  All workers contend on its root.
        //

        Graph.Shape = "star";
        Half = Count + 1;
        for (uint32_t Index = 0; Index < Count; Index++) {
            EDGE Edge = RandomEdge(Random, Half, Index);

            if (Random.Below(2)) {
                Edge.Vertex1 = Half - 1;
            } else {
                Edge.Vertex2 = Half;
            }
            Graph.Edges.push_back(Edge);
        }
        if (Random.Below(2)) {
            PlantSolution(Random, Graph);
        }
        break;

    case 5:

        //
        // One long path, sometimes closed into a single cycle.
        //

        Graph.Shape = "chain";
        Half = Count / 2 + 2;
        for (uint32_t Index = 0; Index < Count; Index++) {
            EDGE Edge;

            Edge.Vertex1 = (Index + 1) / 2;
            Edge.Vertex2 = Half + Index / 2;
            Edge.Rotation = 1 + Random.Below(30);
            Edge.Target = Index;
            Graph.Edges.push_back(Edge);
        }
        if (Count >= 3 && Random.Below(2)) {
            EDGE Edge;

            Edge.Vertex1 = 0;
            Edge.Vertex2 = Half + (Count - 1) / 2;
            Edge.Rotation = 1 + Random.Below(30);
            Edge.Target = Count;
            Graph.Edges.push_back(Edge);
        }
        break;

    case 6:

        //
        // Parallel edges.  Equal rotations make a cycle with no net
        // rotation.  It is solvable only with equal targets.
        //

        Graph.Shape = "parallel";
        Half = std::max<uint32_t>(2, Count / 2 + 1);
        for (uint32_t Index = 0; Index < Count; Index++) {
            EDGE Edge = RandomEdge(Random, Half, Index);

            if (!Graph.Edges.empty() && Random.Below(3) == 0) {
                const EDGE &Twin =
                    Graph.Edges[Random.Below((uint32_t)Graph.Edges.size())];

                Edge.Vertex1 = Twin.Vertex1;
                Edge.Vertex2 = Twin.Vertex2;
                if (Random.Below(2)) {
                    Edge.Rotation = Twin.Rotation;
                }
            }
            Graph.Edges.push_back(Edge);
        }
        if (Random.Below(2)) {
            PlantSolution(Random, Graph);
        }
        break;

    case 7:

        //
        // Small cycle clusters joined by bridges.  A cycle-closing edge
        // races with an edge that links the same root elsewhere.
        //

        Graph.Shape = "bridged-cycles";
        {
            const uint32_t Clusters = 1 + Count / 5;

            Half = Clusters * 2;
            for (uint32_t Cluster = 0; Cluster < Clusters; Cluster++) {
                for (uint32_t Corner = 0; Corner < 4; Corner++) {
                    EDGE Edge;

                    Edge.Vertex1 = Cluster * 2 + (Corner >> 1);
                    Edge.Vertex2 = Half + Cluster * 2 + (Corner & 1);
                    Edge.Rotation = 1 + Random.Below(30);
                    Edge.Target = (uint32_t)Graph.Edges.size();
                    if (Corner < 3 || Random.Below(4) != 0) {
                        Graph.Edges.push_back(Edge);
                    }
                }
                if (Cluster > 0) {
                    EDGE Edge;

                    Edge.Vertex1 = Cluster * 2;
                    Edge.Vertex2 = Half + Random.Below(Cluster) * 2;
                    Edge.Rotation = 1 + Random.Below(30);
                    Edge.Target = (uint32_t)Graph.Edges.size();
                    Graph.Edges.push_back(Edge);
                }
            }
            if (Random.Below(3) != 0) {
                PlantSolution(Random, Graph);
            }
        }
        break;

    case 8:

        //
        // Random targets on a sparse graph.
        //

        Graph.Shape = "sparse-random-targets";
        Half = std::max<uint32_t>(2, Count);
        for (uint32_t Index = 0; Index < Count; Index++) {
            EDGE Edge = RandomEdge(Random, Half, Index);

            Edge.Target = Random.Below(PH_ALGEBRAIC_MERSENNE31);
            Graph.Edges.push_back(Edge);
        }
        Graph.OrdinalTargets = false;
        break;

    default:

        //
        // A planted solution with one target disturbed.
        //

        Graph.Shape = "planted-disturbed";
        Half = std::max<uint32_t>(2, Count / 3 + 1);
        for (uint32_t Index = 0; Index < Count; Index++) {
            Graph.Edges.push_back(RandomEdge(Random, Half, Index));
        }
        PlantSolution(Random, Graph);
        {
            EDGE &Edge =
                Graph.Edges[Random.Below((uint32_t)Graph.Edges.size())];

            Edge.Target = (Edge.Target + 1 + Random.Below(1000)) %
                          PH_ALGEBRAIC_MERSENNE31;
        }
        break;
    }

    Graph.Vertices = Half * 2;

    //
    // Shuffle so that insertion order is unrelated to structure.
    //

    for (uint32_t Index = (uint32_t)Graph.Edges.size(); Index > 1; Index--) {
        std::swap(Graph.Edges[Index - 1], Graph.Edges[Random.Below(Index)]);
    }

    return Graph;
}

//
// One concurrent run over shared state.
//

struct RUN {
    const GRAPH *Graph;
    std::vector<uint64_t> Words;
    std::vector<uint32_t> Table;
    std::atomic<uint32_t> Inconsistent;
    std::atomic<uint64_t> Results[5];
    uint32_t Workers;
};

void
InsertShare(RUN &Run, uint32_t Worker)
{
    const std::vector<EDGE> &Edges = Run.Graph->Edges;

    try {
        for (size_t Index = Worker;
             Index < Edges.size();
             Index += Run.Workers) {
            const EDGE &Edge = Edges[Index];
            PH_ROT31_EDGE_RESULT Result;

            Result = PhRot31AddEdge(Run.Words.data(),
                                    Edge.Vertex1,
                                    Edge.Vertex2,
                                    Edge.Rotation,
                                    Edge.Target);

            Run.Results[Result].fetch_add(1, std::memory_order_relaxed);
            if (Result == PhRot31EdgeInconsistent) {
                Run.Inconsistent.store(1, std::memory_order_relaxed);
            }
        }
    } catch (const BUDGET_EXCEEDED &) {
    }
}

void
ResolveShare(RUN &Run, uint32_t Worker)
{
    try {
        for (uint32_t Vertex = Worker;
             Vertex < Run.Graph->Vertices;
             Vertex += Run.Workers) {
            Run.Table[Vertex] = PhRot31Resolve(Run.Words.data(), Vertex);
        }
    } catch (const BUDGET_EXCEEDED &) {
    }
}

uint64_t
PhaseBudget(const GRAPH &Graph)
{
    return 100000 + 4000 * (Graph.Edges.size() + Graph.Vertices);
}

void
ResetRun(RUN &Run, const GRAPH &Graph, uint32_t Workers)
{
    Run.Graph = &Graph;
    Run.Workers = Workers;
    Run.Words.resize(Graph.Vertices);
    Run.Table.assign(Graph.Vertices, UINT32_MAX);
    Run.Inconsistent.store(0);
    FailedSwapCount.store(0);
    BudgetExceeded.store(false);

    for (auto &Result : Run.Results) {
        Result.store(0);
    }

    for (uint32_t Vertex = 0; Vertex < Graph.Vertices; Vertex++) {
        Run.Words[Vertex] = PhRot31PackWord(Vertex, 0, 0);
    }
}

//
// The schedule engine.  Each worker is a coroutine on its own stack.
//

const size_t StackSize = 256 * 1024;
const uint32_t MaxWorkers = 8;

struct SCHEDULER {
    ucontext_t Main;
    ucontext_t Contexts[MaxWorkers];
    std::vector<char> Stacks[MaxWorkers];
    bool Done[MaxWorkers];
    RUN *Run;
    uint32_t Current;
    bool Resolving;
    uint64_t Switches;
};

SCHEDULER Scheduler;

void
ScheduleYield()
{
    Scheduler.Switches++;
    swapcontext(&Scheduler.Contexts[Scheduler.Current], &Scheduler.Main);
}

void
WorkerEntry(int Worker)
{
    if (Scheduler.Resolving) {
        ResolveShare(*Scheduler.Run, (uint32_t)Worker);
    } else {
        InsertShare(*Scheduler.Run, (uint32_t)Worker);
    }

    Scheduler.Done[Worker] = true;
}

void
RunPhaseOnSchedule(RUN &Run, RANDOM &Random, bool Resolving)
/*++

Routine Description:

    Run one phase to completion, choosing a worker at every memory
    operation.

Arguments:

    Run - Supplies the shared state.

    Random - Supplies the schedule.

    Resolving - Supplies false to insert edges and true to resolve.

Return Value:

    None.

--*/
{
    const uint32_t Workers = Run.Workers;
    const uint32_t Policy = Random.Below(4);
    uint32_t Priorities[MaxWorkers];
    uint32_t Remaining = Workers;
    uint32_t Quantum = 0;
    uint32_t Last = 0;

    Scheduler.Run = &Run;
    Scheduler.Resolving = Resolving;

    for (uint32_t Worker = 0; Worker < Workers; Worker++) {
        if (Scheduler.Stacks[Worker].empty()) {
            Scheduler.Stacks[Worker].resize(StackSize);
        }

        getcontext(&Scheduler.Contexts[Worker]);
        Scheduler.Contexts[Worker].uc_stack.ss_sp =
            Scheduler.Stacks[Worker].data();
        Scheduler.Contexts[Worker].uc_stack.ss_size = StackSize;
        Scheduler.Contexts[Worker].uc_link = &Scheduler.Main;
        makecontext(&Scheduler.Contexts[Worker],
                    (void (*)())WorkerEntry,
                    1,
                    (int)Worker);
        Scheduler.Done[Worker] = false;
        Priorities[Worker] = Random.Below(1u << 30);
    }

    OperationsLeft = PhaseBudget(*Run.Graph);
    ActiveEngine = EngineSchedule;

    while (Remaining != 0) {
        uint32_t Pick = Last;

        switch (Policy) {

        case 0:

            //
            // Uniform.  Switch at every operation.
            //

            Pick = Random.Below(Workers);
            break;

        case 1:

            //
            // Sticky.  Long runs with occasional preemption.
            //

            if (Scheduler.Done[Last] || Random.Below(8) == 0) {
                Pick = Random.Below(Workers);
            }
            break;

        case 2:

            //
            // Priority.  Run the highest and sometimes demote it.
            //

            if (Random.Below(16) == 0) {
                Priorities[Last] = Random.Below(1u << 30);
            }
            Pick = 0;
            for (uint32_t Worker = 0; Worker < Workers; Worker++) {
                if (Scheduler.Done[Pick] ||
                    (!Scheduler.Done[Worker] &&
                     Priorities[Worker] > Priorities[Pick])) {
                    Pick = Worker;
                }
            }
            break;

        default:

            //
            // Round-robin with a random quantum.
            //

            if (Quantum == 0 || Scheduler.Done[Last]) {
                Pick = (Last + 1) % Workers;
                Quantum = 1 + Random.Below(6);
            }
            Quantum--;
            break;
        }

        while (Scheduler.Done[Pick]) {
            Pick = (Pick + 1) % Workers;
        }

        Last = Pick;
        Scheduler.Current = Pick;
        swapcontext(&Scheduler.Main, &Scheduler.Contexts[Pick]);

        if (Scheduler.Done[Pick]) {
            Remaining--;
        }
    }

    ActiveEngine = EngineNone;
    OperationsLeft = UINT64_MAX;
}

//
// The thread engine.  A fixed pool waits on a generation counter.
//

struct POOL {
    std::vector<std::thread> Threads;
    std::atomic<uint64_t> Generation{0};
    std::atomic<uint32_t> Finished{0};
    std::atomic<bool> Stop{false};
    RUN *Run = nullptr;
    bool Resolving = false;
    uint32_t Workers = 0;
};

void
PoolWorker(POOL *Pool, uint32_t Worker, uint64_t Seed)
{
    RANDOM Random(Seed);
    uint64_t Seen = 0;

    PauseRandom = &Random;

    for (;;) {
        uint64_t Generation;

        while ((Generation = Pool->Generation.load()) == Seen) {
            if (Pool->Stop.load()) {
                return;
            }
        }
        Seen = Generation;

        if (Worker < Pool->Run->Workers) {
            OperationsLeft = PhaseBudget(*Pool->Run->Graph);
            if (Pool->Resolving) {
                ResolveShare(*Pool->Run, Worker);
            } else {
                InsertShare(*Pool->Run, Worker);
            }
        }

        Pool->Finished.fetch_add(1);
    }
}

void
RunPhaseOnThreads(POOL &Pool, RUN &Run, bool Resolving)
{
    Pool.Run = &Run;
    Pool.Resolving = Resolving;
    Pool.Finished.store(0);
    ActiveEngine = EngineThreads;
    Pool.Generation.fetch_add(1);

    while (Pool.Finished.load() != Pool.Workers) {
        std::this_thread::yield();
    }

    ActiveEngine = EngineNone;
}

//
// Checks.
//

struct TOTALS {
    uint64_t Graphs = 0;
    uint64_t Solvable = 0;
    uint64_t Unsolvable = 0;
    uint64_t Failures = 0;
    uint64_t Edges = 0;
    uint64_t Results[5] = {0, 0, 0, 0, 0};
    uint64_t FailedSwaps = 0;
    uint64_t Switches = 0;
};

bool
Fail(const GRAPH &Graph, uint64_t GraphSeed, const char *Reason)
{
    if (!InjectBug) {
        fprintf(stderr,
                "FAILURE shape=%s vertices=%u edges=%zu seed=%llu: %s\n",
                Graph.Shape,
                Graph.Vertices,
                Graph.Edges.size(),
                (unsigned long long)GraphSeed,
                Reason);
    }

    return false;
}

bool
CheckRun(const GRAPH &Graph, const RUN &Run, uint64_t GraphSeed)
/*++

Routine Description:

    Compare a finished concurrent run with the oracle and check the forest.

Arguments:

    Graph - Supplies the graph.

    Run - Supplies the words and table the workers produced.

    GraphSeed - Supplies the seed to report on failure.

Return Value:

    True if every check passed.

--*/
{
    const ORACLE_RESULT Oracle = SolveWithOracle(Graph);
    const bool Solvable = (Run.Inconsistent.load() == 0);
    const uint32_t Vertices = Graph.Vertices;
    std::vector<uint32_t> RootsIn(Oracle.Components, 0);
    std::vector<uint32_t> OpenRootsIn(Oracle.Components, 0);
    uint64_t Processed = 0;
    uint32_t Roots = 0;

    if (BudgetExceeded.load()) {
        return Fail(Graph, GraphSeed,
                    "operation budget exceeded (livelock or parent cycle)");
    }

    for (const auto &Result : Run.Results) {
        Processed += Result.load();
    }

    if (Processed != Graph.Edges.size()) {
        return Fail(Graph, GraphSeed, "an edge was not processed");
    }

    if (Solvable != Oracle.Solvable) {
        return Fail(Graph, GraphSeed,
                    Solvable ? "false solvable verdict" :
                               "false unsolvable verdict");
    }

    //
    // The links form a forest whatever the verdict.  Two pinned trees
    // joined by an edge stay apart, since that edge only checks them.  An
    // open root must therefore be the only root of its component.
    //

    for (uint32_t Vertex = 0; Vertex < Vertices; Vertex++) {
        uint32_t Current = Vertex;
        uint32_t Steps = 0;

        while (PhRot31WordParent(Run.Words[Current]) != Current) {
            Current = PhRot31WordParent(Run.Words[Current]);
            if (++Steps > Vertices) {
                return Fail(Graph, GraphSeed, "parent chain has a cycle");
            }
        }

        if (Oracle.Component[Current] != Oracle.Component[Vertex]) {
            return Fail(Graph, GraphSeed, "link crosses components");
        }

        if (Current == Vertex) {
            Roots++;
            RootsIn[Oracle.Component[Vertex]]++;
            if (PhRot31WordShift(Run.Words[Vertex]) != PH_ROT31_PINNED) {
                OpenRootsIn[Oracle.Component[Vertex]]++;
            }
        }
    }

    for (uint32_t Index = 0; Index < Oracle.Components; Index++) {
        if (RootsIn[Index] == 0 ||
            (RootsIn[Index] > 1 && OpenRootsIn[Index] != 0)) {
            return Fail(Graph, GraphSeed,
                        "component has an open root beside another root");
        }
    }

    if (Run.Results[PhRot31EdgeLinked].load() != Vertices - Roots) {
        return Fail(Graph, GraphSeed, "wrong number of links");
    }

    if (!Solvable) {
        return true;
    }

    if (Run.Table != Oracle.Table) {
        return Fail(Graph, GraphSeed, "table differs from the oracle");
    }

    for (const EDGE &Edge : Graph.Edges) {
        uint64_t Left = PowerMod(2, Edge.Rotation) *
                        Run.Table[Edge.Vertex1] % Modulus;

        if ((Left + Modulus - Run.Table[Edge.Vertex2]) % Modulus !=
            Edge.Target) {
            return Fail(Graph, GraphSeed, "edge equation violated");
        }
    }

    if (Graph.OrdinalTargets) {
        std::vector<uint8_t> Seen(Graph.Edges.size(), 0);

        for (const EDGE &Edge : Graph.Edges) {
            uint32_t Index = PhAlgebraicSubP(
                PhAlgebraicRot31(Run.Table[Edge.Vertex1], Edge.Rotation),
                Run.Table[Edge.Vertex2]
            );

            if (Index >= Seen.size() || Seen[Index]) {
                return Fail(Graph, GraphSeed, "lookup is not a bijection");
            }
            Seen[Index] = 1;
        }
    }

    //
    // Every word agrees with the table.  An open root holds zero and is
    // the smallest vertex of its component.
    //

    for (uint32_t Vertex = 0; Vertex < Vertices; Vertex++) {
        const uint64_t Word = Run.Words[Vertex];
        const uint32_t Parent = PhRot31WordParent(Word);
        const uint32_t Shift = PhRot31WordShift(Word);

        if (Parent != Vertex) {
            uint64_t Expected =
                (PowerMod(2, Shift) * Run.Table[Parent] +
                 PhRot31WordOffset(Word)) % Modulus;

            if (Shift > 30 || Expected != Run.Table[Vertex]) {
                return Fail(Graph, GraphSeed, "link word is inconsistent");
            }

            if (Parent > Vertex &&
                PhRot31WordShift(Run.Words[Parent]) != PH_ROT31_PINNED) {
                return Fail(Graph, GraphSeed,
                            "link ascends to an unpinned vertex");
            }
        } else if (Shift == PH_ROT31_PINNED) {
            if (PhRot31WordOffset(Word) != Run.Table[Vertex]) {
                return Fail(Graph, GraphSeed, "pinned value is wrong");
            }
        } else if (Word != PhRot31PackWord(Vertex, 0, 0) ||
                   Run.Table[Vertex] != 0) {
            return Fail(Graph, GraphSeed, "open root is not canonical");
        }
    }

    return true;
}

void
Accumulate(TOTALS &Totals, const GRAPH &Graph, const RUN &Run, bool Passed)
{
    Totals.Graphs++;
    Totals.Edges += Graph.Edges.size();
    Totals.FailedSwaps += FailedSwapCount.load();

    for (uint32_t Index = 0; Index < 5; Index++) {
        Totals.Results[Index] += Run.Results[Index].load();
    }

    if (Run.Inconsistent.load()) {
        Totals.Unsolvable++;
    } else {
        Totals.Solvable++;
    }

    if (!Passed) {
        Totals.Failures++;
    }
}

void
Report(const char *Name, const TOTALS &Totals)
{
    printf("%-8s graphs=%llu solvable=%llu unsolvable=%llu edges=%llu "
           "linked=%llu redundant=%llu pinned=%llu checked=%llu "
           "inconsistent=%llu failed-swaps=%llu switches=%llu "
           "failures=%llu\n",
           Name,
           (unsigned long long)Totals.Graphs,
           (unsigned long long)Totals.Solvable,
           (unsigned long long)Totals.Unsolvable,
           (unsigned long long)Totals.Edges,
           (unsigned long long)Totals.Results[PhRot31EdgeLinked],
           (unsigned long long)Totals.Results[PhRot31EdgeRedundant],
           (unsigned long long)Totals.Results[PhRot31EdgePinned],
           (unsigned long long)Totals.Results[PhRot31EdgeChecked],
           (unsigned long long)Totals.Results[PhRot31EdgeInconsistent],
           (unsigned long long)Totals.FailedSwaps,
           (unsigned long long)Totals.Switches,
           (unsigned long long)Totals.Failures);
}

bool
CheckInverseTable()
{
    for (uint32_t Shift = 1; Shift <= 30; Shift++) {
        uint64_t Value = (1ull << Shift) - 1;

        if (Value * PhRot31InverseOfPowerMinusOne(Shift) % Modulus != 1) {
            fprintf(stderr, "Inverse table entry %u is wrong\n", Shift);
            return false;
        }
    }

    return true;
}

} // namespace

int
main(int NumberOfArguments, char **Arguments)
{
    uint64_t ScheduleGraphs = 12000;
    uint64_t ThreadGraphs = 4000;
    uint64_t Seed = 20261227;
    uint32_t Threads = 8;
    TOTALS ScheduleTotals;
    TOTALS ThreadTotals;
    RUN Run;

    for (int Index = 1; Index < NumberOfArguments; Index++) {
        const std::string Argument = Arguments[Index];
        const bool HasValue = (Index + 1 < NumberOfArguments);

        if (Argument == "--inject-bug") {
            InjectBug = true;
        } else if (Argument == "--schedule-graphs" && HasValue) {
            ScheduleGraphs = strtoull(Arguments[++Index], nullptr, 10);
        } else if (Argument == "--thread-graphs" && HasValue) {
            ThreadGraphs = strtoull(Arguments[++Index], nullptr, 10);
        } else if (Argument == "--threads" && HasValue) {
            Threads = (uint32_t)strtoul(Arguments[++Index], nullptr, 10);
        } else if (Argument == "--seed" && HasValue) {
            Seed = strtoull(Arguments[++Index], nullptr, 10);
        } else {
            fprintf(stderr,
                    "Usage: %s [--schedule-graphs N] [--thread-graphs N] "
                    "[--threads N] [--seed N] [--inject-bug]\n",
                    Arguments[0]);
            return 2;
        }
    }

    if (Threads < 2 || Threads > 64) {
        fprintf(stderr, "Expected between 2 and 64 threads\n");
        return 2;
    }

    if (!CheckInverseTable()) {
        return 1;
    }

    //
    // Exact schedules over small graphs, where every edge contends.
    //

    for (uint64_t Index = 0; Index < ScheduleGraphs; Index++) {
        const uint64_t GraphSeed = Seed + Index * 2 + 1;
        RANDOM Random(GraphSeed);
        const GRAPH Graph = MakeGraph(Random, 1 + Random.Below(40));
        const uint32_t Workers = 2 + Random.Below(MaxWorkers - 1);
        bool Passed;

        ResetRun(Run, Graph, Workers);
        Scheduler.Switches = 0;
        RunPhaseOnSchedule(Run, Random, false);
        RunPhaseOnSchedule(Run, Random, true);
        Passed = CheckRun(Graph, Run, GraphSeed);
        Accumulate(ScheduleTotals, Graph, Run, Passed);
        ScheduleTotals.Switches += Scheduler.Switches;
    }

    Report("schedule", ScheduleTotals);

    //
    // Real threads over small and medium graphs.
    //

    if (ThreadGraphs != 0) {
        POOL Pool;

        Pool.Workers = Threads;
        for (uint32_t Worker = 0; Worker < Threads; Worker++) {
            Pool.Threads.emplace_back(PoolWorker,
                                      &Pool,
                                      Worker,
                                      Seed * 31 + Worker);
        }

        for (uint64_t Index = 0; Index < ThreadGraphs; Index++) {
            const uint64_t GraphSeed = Seed + Index * 2 + 2;
            RANDOM Random(GraphSeed);
            const uint32_t MaxEdges =
                (Random.Below(4) == 0 ? 4096 : 8 + Random.Below(256));
            const GRAPH Graph = MakeGraph(Random, MaxEdges);
            bool Passed;

            ResetRun(Run, Graph, Threads);
            RunPhaseOnThreads(Pool, Run, false);
            RunPhaseOnThreads(Pool, Run, true);
            Passed = CheckRun(Graph, Run, GraphSeed);
            Accumulate(ThreadTotals, Graph, Run, Passed);
        }

        Pool.Stop.store(true);
        for (std::thread &Thread : Pool.Threads) {
            Thread.join();
        }

        Report("threads", ThreadTotals);
    }

    const uint64_t Failures = ScheduleTotals.Failures + ThreadTotals.Failures;
    const uint64_t Graphs = ScheduleTotals.Graphs + ThreadTotals.Graphs;

    if (InjectBug) {
        printf("injected bug detected in %llu of %llu graphs: %s\n",
               (unsigned long long)Failures,
               (unsigned long long)Graphs,
               Failures != 0 ? "PASSED" : "FAILED");
        return Failures != 0 ? 0 : 1;
    }

    printf("%llu graphs, %llu failures: %s\n",
           (unsigned long long)Graphs,
           (unsigned long long)Failures,
           Failures == 0 ? "PASSED" : "FAILED");
    return Failures == 0 ? 0 : 1;
}
