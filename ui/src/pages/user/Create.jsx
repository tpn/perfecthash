// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import { Fragment, useEffect, useState } from "react";
import { useRunningCommand } from "../../useRunningCommand.js";
import { usePlatform } from "../../usePlatform.js";
import { hashOptions } from "../../hashes.js";
import {
  createCommand, defaults, endpointObjectives, objectives, presets, subsetObjective, tuningDefault
} from "./createCommand.js";

export default function UserCreate() {
  const { windows, pending, platformInfo, platformError, retryPlatform } = usePlatform();
  const [values, setForm] = useState(defaults);
  const form = { ...values, shell: values.shell || (windows ? "powershell" : "posix") };
  const [copyStatus, setCopyStatus] = useState("");
  const [result, setResult] = useState(null);
  const [runState, setRunState] = useState("idle");
  const busy = runState !== "idle";
  useRunningCommand(busy);
  const bulk = form.mode === "bulk";
  const gpu = form.algorithm === "Chm02";
  const fastRange = form.graph === "--UseFastRange";
  const withScore = form.tuning === "--TuneBestGraphWithScore";
  // Another tab may change the selected build while this request is running.
  const [submitted, setSubmitted] = useState(null);
  const command = submitted ?? createCommand(form);
  const waitingForShell = pending && !values.shell;
  const runnerUrl = import.meta.env.VITE_RUNNER_URL;
  const previewOnly = !runnerUrl && platformInfo &&
    windows !== (form.shell === "powershell");
  const runDisabled = waitingForShell || (!runnerUrl && (!platformInfo || command.missingCli)) || previewOnly ||
    Boolean(command.error) || busy;

  useEffect(() => {
    const refresh = (event) => {
      if (!["perfecthash.buildDir", "perfecthash.buildProfiles"].includes(event.key)) return;
      setCopyStatus("");
      // Recompute the idle preview. In-flight commands and results stay pinned.
      setForm((current) => ({ ...current }));
    };
    window.addEventListener("storage", refresh);
    return () => window.removeEventListener("storage", refresh);
  }, []);

  const update = (changes) => {
    setCopyStatus("");
    setSubmitted(null);
    setResult(null);
    setForm(changes ? { ...values, ...changes } : defaults);
  };

  const field = (key) => ({
    value: form[key],
    onChange: (event) => update({ [key]: event.target.value })
  });

  const flag = (key, label, fromExtra = false) => (
    <label className="option">
      <input
        type="checkbox"
        checked={fromExtra || Boolean(form[key])}
        disabled={fromExtra}
        onChange={(event) => update({ [key]: event.target.checked })}
      />
      {label}{fromExtra && " (set in Extra arguments)"}
    </label>
  );

  const changeTuning = (event) => {
    const tuning = event.target.value;
    if (tuning === "--TuneBestGraphWithScore") {
      update({ tuning, shortlist: "3", objective: form.objective === tuningDefault ? tuningDefault : "" });
    } else {
      update({ tuning });
    }
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(command.preview);
      setCopyStatus("Command copied.");
    } catch {
      setCopyStatus("Clipboard unavailable. Select the command to copy it.");
    }
  };

  const handleRun = async () => {
    if (runDisabled) return;
    // Recheck the displayed executable before launching, including a rerun.
    const current = createCommand(form);
    if (current.executable !== command.executable || current.missingCli !== command.missingCli) {
      setSubmitted(null);
      setCopyStatus("");
      setResult({ error: "The selected build changed. Check the updated command before running." });
      return;
    }
    setSubmitted(command);
    setRunState("running");
    setResult(null);
    try {
      const response = await fetch(runnerUrl || "/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ executable: command.executable, args: command.args })
      });
      const payload = await response.json().catch(() => null);
      if (response.ok && (Number.isInteger(payload?.exitCode) || payload?.signal)) {
        setResult(payload);
      } else if (payload?.started === false || (response.status >= 400 && response.status < 500)) {
        setResult({ error: payload?.error || "Runner rejected the command." });
      } else {
        // An intermediary can return a JSON error before the writer exits.
        setRunState("unconfirmed");
        return;
      }
      setRunState("idle");
    } catch {
      // Losing the response does not stop a writer on the runner.
      setRunState("unconfirmed");
    }
  };

  return (
    <div className="page-grid create-page">
      <section className="panel" style={{ "--stagger": 1 }}>
        <p className="eyebrow">User / Create</p>
        <h2>Create perfect hash command</h2>
        <fieldset disabled={busy} className="flag-group">
          <div className="mode-toggle">
            {["create", "bulk"].map((mode) => (
              <button
                key={mode}
                type="button"
                aria-pressed={form.mode === mode}
                className={form.mode === mode ? "toggle active" : "toggle"}
                onClick={() => {
                  if (form.mode !== mode) {
                    update({ mode, executable: "", keysSubset: "",
                      objective: form.objective === subsetObjective ? "" : form.objective });
                  }
                }}
              >
                {mode === "create" ? "Create" : "Bulk Create"}
              </button>
            ))}
          </div>

          <div className="form-grid">
            <label className="full">
              {bulk ? "Keys directory" : "Keys path"}
              <input placeholder={bulk ? "keys" : "keys/HologramWorld-31016.keys"} {...field("keys")} />
            </label>
            <label>
              Key width
              <select {...field("width")} value={command.width}>
                <option value="auto">{command.text ? "Automatic · 32 or 64 bits" : "Default · 32 bits"}</option>
                <option value="8">8 bits</option>
                <option value="16">16 bits</option>
                <option value="32">32 bits</option>
                <option value="64">64 bits</option>
                {!command.text && <option value="infer">Infer from filename</option>}
              </select>
            </label>
            <label>
              Output directory
              <input placeholder="./out" {...field("output")} />
            </label>
          </div>
          {command.text && (
            <p className="flag-hint">
              Use one unsigned decimal or 0x value per line. Automatic selects
              64 bits if any value exceeds 4294967295. Explicit widths reject overflow.
            </p>
          )}
          {command.width === "infer" && (
            <p className="flag-hint">
              The final number before the extension must be 8, 16, 32 or 64.
              Other names, including HologramWorld-31016.keys, default to 32 bits.
            </p>
          )}
          {(command.width === "64" || (command.text && command.width === "auto")) && (
            <p className="flag-hint">
              Native 64-bit C output requires Chm01 with MultiplyShiftR or
              MultiplyShiftRX. Keys downsize to 32 bits when possible.
            </p>
          )}

          <h3>Graph layout</h3>
          <div className="form-grid">
            <label>
              Algorithm
              <select value={form.algorithm} onChange={(event) =>
                update({ algorithm: event.target.value, tuning: "" })}>
                <option value="Chm01">Chm01 · CPU</option>
                <option value="Chm02">Chm02 · CUDA</option>
              </select>
            </label>
            <label>
              Hash function
              <select {...field("hash")}>
                <option value="">Automatic · {command.defaultHash}</option>
                {hashOptions.map((hash) => <option key={hash}>{hash}</option>)}
              </select>
            </label>
            <label>
              Graph layout
              <select {...field("graph")}>
                <option value="">Classic · power of two</option>
                <option value="--UseBipartiteGraph">Bipartite · power of two</option>
                <option value="--UseFastRange">Bipartite · FastRange</option>
              </select>
            </label>
            <label>
              Max concurrency
              <input type="number" min="0" {...field("concurrency")} />
            </label>
            <label>
              Table elements
              <input type="number" min="1" placeholder="Automatic" {...field("tableElements")} />
            </label>
            {gpu && (
              <label>
                CUDA workers
                <input type="number" min="1" {...field("cuda")} />
              </label>
            )}
            {fastRange && (
              <>
                <label>
                  Asymmetry preset
                  <select {...field("asymmetryPreset")}>
                    <option value="">CLI default</option>
                    {presets.map((value) => <option key={value}>{value}</option>)}
                  </select>
                </label>
                <label>
                  Cache skew
                  <select {...field("cacheSkew")}>
                    <option value="">Layout default</option>
                    <option value="--UseCacheSkew">Enabled</option>
                    <option value="--DisableCacheSkew">Disabled</option>
                  </select>
                </label>
              </>
            )}
          </div>
          <p className="flag-hint">
            All layouts use the And mask. Bipartite layouts handle key zero.
            Leave Table elements blank for automatic fixed sizing.{" "}
            {fastRange
              ? "FastRange needs more elements than keys, in multiples of 64 for 16-bit assignments or 32 for 32-bit assignments. Try XorShiftMultiplyRX or MultiplyXorShiftMultiplyRX for dense graphs."
              : "Choose a power of two at least twice the key count and at least 16."}
          </p>
          {fastRange && (
            <p className="flag-hint">
              Auto sizes the first bank for cache. Active presets and custom banks enable skew
              by default. Specify bank sizes under Advanced options or leave all these controls
              at their defaults to use Table elements.
            </p>
          )}
          {bulk && form.tableElements && (
            <p className="flag-hint">
              One count applies to every file. Check the largest key set and the alignment for each file.
            </p>
          )}
          {gpu && (
            <p className="flag-hint">
              Requires a CUDA build and device. Any remaining workers solve on
              the CPU. Set both worker counts to 1 for a single GPU worker.
            </p>
          )}

          <h3>Search</h3>
          <div className="form-grid">
            <label className="full">
              Search objective
              <select {...field("objective")}>
                <option value="">{form.tuning ? "Default · windowed cache lines" : "First solution"}</option>
                {[...objectives, ...endpointObjectives].map(([value, label]) => (
                  <option key={value} value={value} disabled={withScore && value !== tuningDefault}>
                    {label}
                  </option>
                ))}
                {!bulk && !withScore && (
                  <option value={subsetObjective}>Fewest GPU sectors then cache lines (subset)</option>
                )}
              </select>
            </label>
            {!gpu && (
              <label>
                CPU tuning
                <select value={form.tuning} onChange={changeTuning}>
                  <option value="">Off</option>
                  <option value="--TuneBestGraph">Tune best graph</option>
                  <option value="--TuneBestGraphWithScore">Tune best graph with score</option>
                </select>
              </label>
            )}
            {command.ranked ? (
              <label>
                {form.tuning ? "Max attempts" : "Fixed attempts"}
                <input type="number" min="1" {...field("attempts")} />
              </label>
            ) : (
              <label>
                Max solve attempts
                <input type="number" min="1" placeholder="CLI default" {...field("maxSolveAttempts")} />
              </label>
            )}
            {form.tuning && (
              <>
                <label>
                  Probe order
                  <select {...field("tuneOrder")}>
                    <option>Auto</option>
                    <option>Sorted</option>
                    <option>Random</option>
                  </select>
                </label>
                <label>
                  Shortlist size
                  <select {...field("shortlist")} disabled={withScore}>
                    <option>3</option>
                    <option>5</option>
                  </select>
                </label>
              </>
            )}
            {command.showDtlb && (
              <label>
                Simulated data TLB entries
                <input type="number" min="16" max="256" placeholder="64" {...field("dtlbEntries")} />
              </label>
            )}
            {command.showSubset && (
              <label className="full">
                Keys subset
                <input placeholder="10,50,123,600" required={form.objective === subsetObjective}
                  {...field("keysSubset")} />
              </label>
            )}
          </div>
          {command.showSubset && (
            <p className="flag-hint">
              Supply probe keys in ascending order without repeats. Construction uses all keys.
            </p>
          )}
          {command.canFilter && (
            <div className="options">
              {flag("keyDelta", "Use key delta pre-filter (may skip good candidates)")}
            </div>
          )}
          {form.tuning ? (
            <p className="flag-hint">
              Time finalists on this CPU using 32-bit solver keys. Larger keys must downsize.
              With Auto and no subset, the default mixes sorted and random probes. Select
              windowed cache lines explicitly for sorted probes.
              {withScore && " With score adds assignment work and requires three rules."}
            </p>
          ) : form.objective ? (
            <p className="flag-hint">
              FindBestGraph ranks solutions within the attempt budget. It skips
              ranking below 512 keys by default. A search can exhaust the budget
              without a solution.
            </p>
          ) : (
            <p className="flag-hint">
              Stop at the first solution or the attempt limit. Clear Max solve
              attempts to use the CLI default. The vertex count stays fixed.
            </p>
          )}

          <h3>Outputs</h3>
          <div className="form-grid">
            <label>
              Artifacts
              <select {...field("artifacts")}>
                <option value="">Table and source files</option>
                <option value="--BinaryOnly">Binary table only</option>
                <option value="--NoFileIo">No table or source files</option>
              </select>
            </label>
            <label>
              Console
              <select {...field("verbosity")}>
                <option value="">Normal</option>
                <option value="--Quiet">Quiet</option>
                <option value="--Silent">Silent</option>
              </select>
            </label>
            <label className="full">
              JSONL output (optional)
              <input placeholder="./results.jsonl" {...field("jsonOutput")} />
            </label>
          </div>
          <p className="flag-hint">
            Leave blank to skip telemetry. Enter a file path to replace its contents
            on each run, or use <code>-</code> for standard output.
          </p>
          {!form.artifacts && (
            <p className="flag-hint">
              Use a fresh output directory. Even a failed solve can replace existing source files.
            </p>
          )}
          {form.artifacts === "--BinaryOnly" && (
            <p className="flag-hint">
              Use a fresh destination. An existing table directory moves to old,
              including unrelated files. Keep the .pht1 file and :Info together.
            </p>
          )}
          <div className="options">
            {flag("skipTest", "Skip post-create test and benchmarks")}
            {!form.artifacts && flag("indexOnly", "Generate index only")}
            {form.shell === "powershell" && !form.artifacts && flag(
              "compile",
              command.jitBackend ? `Compile in memory with ${command.jitBackend} JIT` : "Compile outputs with MSBuild",
              command.compileFromExtra
            )}
          </div>

          <details>
            <summary>Advanced options</summary>
            {fastRange && (
              <>
                <p className="flag-hint">
                  Size each bank as a multiple of the key count or an exact element count
                  before alignment. Leave one size blank to derive it from the other.
                </p>
                <div className="form-grid">
                  {[1, 2].map((bank) => (
                    <Fragment key={bank}>
                      <label>
                        Bank {bank} unit
                        <select {...field(`bank${bank}Unit`)}>
                          <option>Ratio</option>
                          <option>Elements</option>
                        </select>
                      </label>
                      <label>
                        Bank {bank} size
                        <input inputMode="decimal" placeholder="Automatic" {...field(`bank${bank}Size`)} />
                      </label>
                    </Fragment>
                  ))}
                </div>
              </>
            )}
            <div className="options">
              {!gpu && !form.graph && flag("jit", "Try LLVM JIT hashing")}
              {flag("largePages", "Try large pages for keys")}
              {command.canSkipVerification && flag("skipVerify", "Skip verification of presorted keys")}
            </div>
            <div className="form-grid">
              <label className="full">
                Extra arguments
                <input placeholder="--Rng=Philox43210 --RngSeed=12345" {...field("extra")} />
              </label>
            </div>
            <p className="flag-hint">
              For a ranked search with a conditional stop, add --MaxAttempts or --MaxSolveTimeInSeconds.
              Check the preview for existing limits.
            </p>
          </details>
          <button type="button" className="button ghost"
            onClick={() => update()}>
            Reset defaults
          </button>
        </fieldset>
      </section>

      <aside className="panel preview-panel" style={{ "--stagger": 2 }}>
        <p className="eyebrow">Command output</p>
        <h2>Preview &amp; run</h2>
        <p>Paths are relative to the repository root. Use a full build with CLI tools.</p>
        <div className="form-grid">
          <label className="full">
            Command shell
            <select disabled={busy} {...field("shell")}>
              <option value="posix">POSIX shell</option>
              <option value="powershell">Windows PowerShell</option>
            </select>
          </label>
          <label className="full">
            Executable path (optional)
            <input disabled={busy} placeholder={command.defaultExe} {...field("executable")} />
          </label>
        </div>
        <pre className="command-preview" data-testid="command-preview">{command.preview}</pre>
        <div className="run-controls">
          <button type="button" className="button ghost" onClick={handleCopy}
            disabled={waitingForShell || Boolean(command.error)}>
            Copy command
          </button>
          <button type="button" className="button" onClick={handleRun}
            disabled={runDisabled}>
            {runState === "running" ? "Running…" : "Run locally"}
          </button>
          {!runnerUrl && platformError && (
            <button type="button" className="button ghost" onClick={retryPlatform}>
              Retry platform detection
            </button>
          )}
        </div>
        {runState === "unconfirmed" && (
          <div role="alert">
            <p>
              Runner connection lost. The command may still be running.
              Check the process on the runner before writing to the same destination again.
            </p>
            <button type="button" className="button ghost" onClick={() => {
              setSubmitted(null);
              setCopyStatus("");
              setRunState("idle");
            }}>
              I verified it stopped
            </button>
          </div>
        )}
        <div role="status">
          {waitingForShell && <p className="status">Detecting runner platform…</p>}
          {!runnerUrl && platformError && <p className="status">{platformError}</p>}
          {!runnerUrl && command.missingCli && (
            <p className="status">
              Online profiles omit CLI tools. Choose a Full build directory or enter an executable path.
            </p>
          )}
          {previewOnly && (
            <p className="status">Preview only. Select {windows ? "Windows PowerShell" : "POSIX shell"} to run locally.</p>
          )}
          {form.shell === "powershell" && !command.error && command.compile && command.jitBackend && (
            <p className="status">{command.jitBackend} JIT compiles the table in memory. MSBuild will be skipped.</p>
          )}
          {command.error && <p className="status">{command.error}</p>}
          {copyStatus && <p className="status">{copyStatus}</p>}
          {result?.error && <p className="status">{result.error}</p>}
          {result && !result.error && (
            <p className="status">
              Process exit code {result.exitCode ?? result.signal ?? "unknown"} ({result.durationMs} ms)
            </p>
          )}
        </div>
        {result?.stdout && <pre className="command-output">{result.stdout}</pre>}
        {result?.stderr && <pre className="command-output error">{result.stderr}</pre>}
        <div className="callout">
          <h3>Check the solve</h3>
          <p>
            A zero exit code can include an unsolved search. Use JSONL output
            to check <code>table_create_result === "S_OK"</code> for each table,
            even with <code>--NoFileIo</code>.
          </p>
          <p>Start the local runner and UI with <code>npm run dev:full</code> in <code>ui/</code>.</p>
        </div>
      </aside>
    </div>
  );
}
