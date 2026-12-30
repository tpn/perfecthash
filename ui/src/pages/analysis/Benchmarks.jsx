// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import { hashOptions } from "../../hashes.js";

const benchmarkCards = [
  {
    title: "Repeat the comparison",
    description:
      "Use the same build, keys, seed and worker count for each pair.",
    steps: [
      "Alternate the order of the runs to check for drift.",
      "Record failed solves separately. Compare SolveMicroseconds only for rows with TableCreateResult = S_OK."
    ]
  },
  {
    title: "Hash family sweep",
    description:
      "Replace XorShiftMultiplyRX in both commands with each hash in turn.",
    steps: hashOptions
  },
  {
    title: "Check CPU dispatch",
    description:
      "To test the solver’s hash JIT, repeat the classic Chm01 run with --TryUseJitHashFunction.",
    steps: [
      "Check UsedJitHashFunction for Y to confirm the JIT ran.",
      "On ARM64, check UsedNeonHashFunction for NEON hashing."
    ]
  }
];

export default function AnalysisBenchmarks() {
  return (
    <div className="stack">
      <section className="panel" style={{ "--stagger": 1 }}>
        <p className="eyebrow">Analysis / Benchmarks</p>
        <h2>Benchmark the good hash set</h2>
        <p>
          Compare classic power-of-two sizing with FastRange’s bipartite
          layout. Try XorShiftMultiplyRX or MultiplyXorShiftMultiplyRX for dense
          fixed-size FastRange graphs. Run this from the repository root in a POSIX shell after
          building the CLI in <code>build/bin</code>.
        </p>
        <pre className="command-preview">{String.raw`mkdir -p out/classic out/fast
./build/bin/PerfectHashCreate keys/HologramWorld-31016.keys out/classic \
  Chm01 XorShiftMultiplyRX And 1 --NoFileIo --Rng=Philox43210 --RngSeed=12345 \
  --MaxSolveAttempts=128
./build/bin/PerfectHashCreate keys/HologramWorld-31016.keys out/fast \
  Chm01 XorShiftMultiplyRX And 1 --NoFileIo --Rng=Philox43210 --RngSeed=12345 \
  --MaxSolveAttempts=128 --UseFastRange`}</pre>
      </section>

      <div className="card-grid">
        {benchmarkCards.map((card, index) => (
          <section
            key={card.title}
            className="panel"
            style={{ "--stagger": index + 2 }}
          >
            <h3>{card.title}</h3>
            <p>{card.description}</p>
            <ul className="list">
              {card.steps.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ul>
          </section>
        ))}
      </div>

      <section className="panel" style={{ "--stagger": 6 }}>
        <h3>Compare graph quality</h3>
        <p>
          Replace <code>--MaxSolveAttempts=128</code> in both commands with the flags below to rank solutions by
          estimated cache locality. Check AttemptThatFoundBestGraph for the
          winning attempt. To measure lookup speed, rerun without{" "}
          <code>--NoFileIo</code> and benchmark the saved table.
        </p>
        <pre className="command-preview">
          --FindBestGraph --BestCoverageType=HighestHardwareLocalityScore --FixedAttempts=128
        </pre>
      </section>
    </div>
  );
}
