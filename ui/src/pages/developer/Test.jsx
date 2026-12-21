import { useEffect, useState } from "react";
import { formatCommand } from "../../command.js";
import { usePlatform } from "../../usePlatform.js";
import TerminalSession from "../../components/TerminalSession.jsx";

const buildTypes = ["Debug", "Release", "RelWithDebInfo", "MinSizeRel"];

const BUILD_DIR_KEY = "perfecthash.buildDir";
const BUILD_CONFIG_KEY = "perfecthash.buildConfig";

// Use the cases registered by tests/CMakeLists.txt so CTest supplies the
// executable, fixtures, toolchain and per-test output directories.
const testFilters = [
  ["All registered tests", ""],
  ["Create and Bulk Create", "^perfecthash[.]cli[.](create|bulk)$"],
  ["BinaryOnly", "^perfecthash[.]cli[.]binary-only$"],
  ["NoFileIo", "^perfecthash[.]cli[.]nofileio$"],
  ["All CLI code generation", "^perfecthash[.]cli[.]codegen([.]|$)"],
  ["Bipartite code generation", "^perfecthash[.]cli[.]codegen[.]bipartite([.]|$)"],
  ["FastRange code generation", "^perfecthash[.]cli[.]codegen[.]fastrange([.]|$)"],
  ["CUDA Chm02", "^perfecthash[.]cuda[.]chm02[.]"]
];

const uiUnitArgs = ["--prefix", "ui", "test"];
const uiE2EArgs = ["--prefix", "ui", "run", "test:e2e"];

const readStorageValue = (key, fallback) => {
  if (typeof window === "undefined") return fallback;
  try {
    const value = window.localStorage.getItem(key);
    return value || fallback;
  } catch (error) {
    return fallback;
  }
};

export default function DeveloperTest() {
  const { platformInfo, platformError, windows } = usePlatform();
  const [buildDir, setBuildDir] = useState(() =>
    readStorageValue(BUILD_DIR_KEY, "build")
  );
  const [buildConfig, setBuildConfig] = useState(() =>
    readStorageValue(BUILD_CONFIG_KEY, "Release")
  );
  const [ctestParallel, setCtestParallel] = useState("");
  const [outputOnFailure, setOutputOnFailure] = useState(true);
  const [ctestRegex, setCtestRegex] = useState("");
  const [session, setSession] = useState(null);
  const [starting, setStarting] = useState(false);
  const [actionStatus, setActionStatus] = useState("");
  const busy = starting || session?.status === "running" || session?.status === "stopping";

  useEffect(() => {
    try {
      window.localStorage.setItem(BUILD_DIR_KEY, buildDir);
      window.localStorage.setItem(BUILD_CONFIG_KEY, buildConfig);
    } catch (error) {
      // Ignore storage errors.
    }
  }, [buildDir, buildConfig]);

  const ctestArgs = ["--test-dir", buildDir, "-C", buildConfig, "--no-tests=error"];
  if (outputOnFailure) ctestArgs.push("--output-on-failure");
  if (ctestParallel) ctestArgs.push("--parallel", ctestParallel);
  if (ctestRegex) ctestArgs.push("-R", ctestRegex);

  const startSession = async (title, command, args) => {
    setStarting(true);
    setActionStatus("");
    try {
      const response = await fetch("/api/terminal/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command, args, cwd: platformInfo?.rootDir })
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Unable to start terminal session.");
      }

      setSession({
        id: payload.id,
        title,
        status: "running",
        minimized: false,
        commandPreview: formatCommand(command, args, windows)
      });
    } catch (error) {
      setActionStatus(error.message);
    } finally {
      setStarting(false);
    }
  };

  const handleSessionToggle = (id) => {
    setSession((current) => {
      if (current?.id !== id) return current;
      return { ...current, minimized: !current.minimized };
    });
  };

  const handleSessionStop = async (id) => {
    setSession((current) => {
      if (current?.id !== id || current.status !== "running") return current;
      return { ...current, status: "stopping" };
    });
    try {
      const response = await fetch("/api/terminal/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id })
      });
      if (!response.ok) throw new Error("Unable to stop terminal session.");
    } catch (error) {
      setActionStatus(error.message);
      setSession((current) => {
        if (current?.id !== id || current.status !== "stopping") return current;
        return { ...current, status: "running" };
      });
    }
  };

  const handleSessionStatus = (id, payload) => {
    if (payload.state !== "exit" && !payload.closed) return;
    setSession((current) => {
      if (current?.id !== id) return current;
      // A failed stream says nothing about the lifetime of the test process.
      if (payload.closed) return { ...current, disconnected: true };
      return {
        ...current,
        disconnected: false,
        status: payload.ok ? "success" : "error",
        exitCode: payload.exitCode
      };
    });
  };

  return (
    <div className="stack">
      <section className="panel" style={{ "--stagger": 1 }}>
        <p className="eyebrow">Developer / Test</p>
        <h2>Verify builds and UI flows</h2>
        <p>
          Run CTest, CLI regression checks, and UI test suites. Defaults track
          the build directory and config selected on the Build page.
        </p>
        {platformError && <p className="status">{platformError}</p>}
        {actionStatus && <p className="status">{actionStatus}</p>}
      </section>

      <section className="panel env-row" style={{ "--stagger": 2 }}>
        <div className="env-row-header">
          <div>
            <h3>CTest</h3>
            <p>Choose a registered suite or edit the test regex to narrow the run.</p>
          </div>
          <button
            type="button"
            className="button"
            onClick={() => startSession("CTest", "ctest", ctestArgs)}
            disabled={busy || !buildDir.trim()}
          >
            Run
          </button>
        </div>
        <div className="form-grid">
          <label>
            Build directory
            <input
              type="text"
              value={buildDir}
              onChange={(event) => setBuildDir(event.target.value)}
            />
          </label>
          <label>
            Build config
            <select
              value={buildConfig}
              onChange={(event) => setBuildConfig(event.target.value)}
            >
              {buildTypes.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
          </label>
          <label>
            Parallel jobs
            <input
              type="number"
              min="1"
              placeholder="8"
              value={ctestParallel}
              onChange={(event) => setCtestParallel(event.target.value)}
            />
          </label>
          <label>
            Output on failure
            <select
              value={outputOnFailure ? "yes" : "no"}
              onChange={(event) => setOutputOnFailure(event.target.value === "yes")}
            >
              <option value="yes">Yes</option>
              <option value="no">No</option>
            </select>
          </label>
          <label>
            Test suite
            <select
              value={ctestRegex}
              onChange={(event) => setCtestRegex(event.target.value)}
            >
              {testFilters.map(([label, pattern]) => (
                <option key={label} value={pattern}>{label}</option>
              ))}
              {!testFilters.some(([, pattern]) => pattern === ctestRegex) && (
                <option value={ctestRegex}>Custom</option>
              )}
            </select>
          </label>
          <label className="full">
            Test regex
            <input
              type="text"
              placeholder="Leave blank to run all registered tests"
              value={ctestRegex}
              onChange={(event) => setCtestRegex(event.target.value)}
            />
          </label>
        </div>
        <p className="env-muted">
          CLI cases require a full build with tests enabled. Code generation
          also needs Cargo. CUDA cases require a CUDA build and a supported GPU.
          CTest reports an error if no tests match.
        </p>
        <pre className="command-preview">
          {formatCommand("ctest", ctestArgs, windows)}
        </pre>
      </section>

      <section className="panel env-row" style={{ "--stagger": 3 }}>
        <div className="env-row-header">
          <div>
            <h3>UI tests</h3>
            <p>Run unit tests or Playwright e2e from the UI workspace.</p>
          </div>
          <div className="run-controls">
            <button
              type="button"
              className="button"
              disabled={busy}
              onClick={() => startSession("UI unit tests", "npm", uiUnitArgs)}
            >
              Unit
            </button>
            <button
              type="button"
              className="button"
              disabled={busy}
              onClick={() => startSession("UI e2e tests", "npm", uiE2EArgs)}
            >
              E2E
            </button>
          </div>
        </div>
        <pre className="command-preview">
          {formatCommand("npm", uiUnitArgs, windows)}
        </pre>
        <pre className="command-preview">
          {formatCommand("npm", uiE2EArgs, windows)}
        </pre>
      </section>

      {session?.disconnected && (
        <section className="panel" role="alert">
          <p>Connection lost. Tests may still be running. Reconnect to check
            their status or verify they stopped before reloading the page.</p>
          <button type="button" className="button" onClick={() => setSession((current) => ({
            ...current,
            disconnected: false,
            retry: (current.retry || 0) + 1
          }))}>
            Reconnect
          </button>
        </section>
      )}
      {session && (
        <TerminalSession
          session={session}
          onToggle={handleSessionToggle}
          onStatusChange={handleSessionStatus}
          onStop={handleSessionStop}
        />
      )}
    </div>
  );
}
