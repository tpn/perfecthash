// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

const overviewCards = [
  {
    title: "Check each solve",
    description:
      "A fixed attempt budget can run out with exit code zero and no solution.",
    steps: [
      "Match keys_name and number_of_keys to your input.",
      'Check table_create_result === "S_OK" before comparing timings.'
    ]
  },
  {
    title: "Read the timings",
    description:
      "solve_microseconds covers the final size and can include work after the winning attempt.",
    steps: [
      "Compare attempts and number_of_vertices to see how much work changed.",
      "Check used_assigned16 for 16-bit assignments."
    ]
  },
  {
    title: "Locate the table",
    description:
      "With --BinaryOnly, keep the .pht1 file and its :Info metadata together.",
    steps: [
      "--NoFileIo skips table and source generation. You can still request JSONL telemetry.",
      "Use --JsonOutput=- to stream results to standard output."
    ]
  }
];

export default function AnalysisOverview() {
  return (
    <div className="stack">
      <section className="panel" style={{ "--stagger": 1 }}>
        <p className="eyebrow">Analysis / Overview</p>
        <h2>Collect and interpret results</h2>
        <p>
          Set JSONL output in Create or pass <code>--JsonOutput=results.jsonl</code>.
          Each completed solve writes one JSON object per line.
          For a bulk run, check that every expected input has a record.
        </p>
      </section>

      <div className="card-grid">
        {overviewCards.map((card, index) => (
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
        <h3>Measure lookup performance</h3>
        <p>
          A nonmember can hash to an occupied slot. If queries can miss,
          include the cost of checking the original key. These examples use
          the online API and run separately from Create.
        </p>
        <ul className="list">
          <li>
            <a href="https://github.com/tpn/perfecthash/tree/main/examples/downsize-64-128">
              <u>Checked lookup</u>
            </a>{" "}
            compares projected CHM and CompactPilot on wide keys.
          </li>
          <li>
            <a href="https://github.com/tpn/perfecthash/tree/main/examples/cpp-console-online-jit">
              <u>CPU JIT</u>
            </a>{" "}
            demonstrates RawDog and LLVM lookup code generation.
          </li>
          <li>
            <a href="https://github.com/tpn/perfecthash/tree/main/examples/cpp-console-online-cuda-nvrtc">
              <u>CUDA lookup</u>
            </a>{" "}
            times construction and GPU queries separately with runtime-compiled
            or precompiled kernels.
          </li>
        </ul>
      </section>
    </div>
  );
}
