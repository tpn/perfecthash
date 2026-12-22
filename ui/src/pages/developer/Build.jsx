import { useEffect, useMemo, useState } from "react";
import { buildDirectoryKey, formatCommand } from "../../command.js";
import { usePlatform } from "../../usePlatform.js";
import TerminalSession, { useTerminalSession } from "../../components/TerminalSession.jsx";

const buildTypes = ["Debug", "Release", "RelWithDebInfo", "MinSizeRel"];

const BUILD_DIR_KEY = "perfecthash.buildDir";
const BUILD_PROFILES_KEY = "perfecthash.buildProfiles";
const BUILD_CONFIG_KEY = "perfecthash.buildConfig";
const INSTALL_PREFIX_KEY = "perfecthash.installPrefix";
const CARGO_EXECUTABLE_KEY = "perfecthash.cargoExecutable";

const readStorageValue = (key, fallback) => {
  if (typeof window === "undefined") return fallback;
  try {
    const value = window.localStorage.getItem(key);
    return value || fallback;
  } catch (error) {
    return fallback;
  }
};

const generatorOptions = [
  { value: "Ninja", label: "Ninja" },
  { value: "Ninja Multi-Config", label: "Ninja Multi-Config" },
  { value: "Unix Makefiles", label: "Unix Makefiles" },
  { value: "Visual Studio 17 2022", label: "Visual Studio 17 2022" }
];

const multiConfigGenerators = new Set([
  "Ninja Multi-Config",
  "Visual Studio 17 2022"
]);

export default function DeveloperBuild() {
  const { platformInfo, platformError, retryPlatform, windows } = usePlatform();
  const [sourceDir, setSourceDir] = useState(".");
  const [buildDir, setBuildDir] = useState(
    readStorageValue(BUILD_DIR_KEY, "build")
  );
  const [installPrefix, setInstallPrefix] = useState(
    readStorageValue(INSTALL_PREFIX_KEY, "install")
  );
  const [cargoExecutable, setCargoExecutable] = useState(
    readStorageValue(CARGO_EXECUTABLE_KEY, "")
  );
  const [enableNativeArch, setEnableNativeArch] = useState(true);
  const [profiles, setProfiles] = useState(() => {
    try {
      return JSON.parse(readStorageValue(BUILD_PROFILES_KEY, "{}")) ?? {};
    } catch {
      return {};
    }
  });
  const profileKey = buildDirectoryKey(buildDir, windows);
  const settings = profiles[profileKey] ?? {};
  const { profile = "full", restoreDefaults = false } = settings;
  const generator = settings.generator || (windows ? "Visual Studio 17 2022" : "Ninja");
  const updateSettings = (changes) => {
    setProfiles((current) => ({
      ...current,
      [profileKey]: { ...current[profileKey], ...changes }
    }));
  };
  const [enableGBench, setEnableGBench] = useState(false);
  const [enableTests, setEnableTests] = useState(true);
  const [enableInstall, setEnableInstall] = useState(true);
  const [enableCuda, setEnableCuda] = useState(false);
  const [enablePenter, setEnablePenter] = useState(false);
  const [cudaArch, setCudaArch] = useState("");
  const [buildConfig, setBuildConfig] = useState(
    readStorageValue(BUILD_CONFIG_KEY, "Release")
  );
  const [buildTarget, setBuildTarget] = useState("");
  const [buildParallel, setBuildParallel] = useState("");
  const [cleanFirst, setCleanFirst] = useState(false);
  const [installComponent, setInstallComponent] = useState("");
  const [resetBeforeConfigure, setResetBeforeConfigure] = useState(false);
  const [actionStatus, setActionStatus] = useState("");
  const { busy, startSession, terminalProps } = useTerminalSession({
    platformInfo,
    windows,
    onError: setActionStatus
  });

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      window.localStorage.setItem(BUILD_DIR_KEY, buildDir);
      window.localStorage.setItem(BUILD_PROFILES_KEY, JSON.stringify(profiles));
    } catch (error) {
      // Ignore storage errors.
    }
  }, [buildDir, profiles]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      window.localStorage.setItem(BUILD_CONFIG_KEY, buildConfig);
    } catch (error) {
      // Ignore storage errors.
    }
  }, [buildConfig]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      window.localStorage.setItem(INSTALL_PREFIX_KEY, installPrefix);
    } catch (error) {
      // Ignore storage errors.
    }
  }, [installPrefix]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      window.localStorage.setItem(CARGO_EXECUTABLE_KEY, cargoExecutable);
    } catch (error) {
      // Ignore storage errors.
    }
  }, [cargoExecutable]);

  const isMultiConfig = useMemo(
    () => multiConfigGenerators.has(generator),
    [generator]
  );

  const configureArgs = useMemo(() => {
    const args = ["-S", sourceDir, "-B", buildDir];
    if (resetBeforeConfigure) args.push("--fresh");
    args.push(`-DPERFECTHASH_BUILD_PROFILE=${profile}`);
    if (profile === "full") {
      // Online profiles force four cache entries. Full preserves their values.
      args.push("-DPERFECTHASH_BUILD_EXES=ON");
      if (restoreDefaults && !resetBeforeConfigure) {
        args.push(
          "-UPERFECTHASH_ENABLE_LLVM",
          "-UPERFECTHASH_ENABLE_RAWDOG_JIT",
          "-UPERFECTHASH_ENABLE_EMBEDDED_ERROR_STRINGS"
        );
      }
    }
    if (enableTests) {
      args.push("-DBUILD_TESTING=ON");
      args.push(`-DPERFECTHASH_ENABLE_GBENCH=${enableGBench ? "ON" : "OFF"}`);
    }
    if (generator) {
      args.push("-G", generator);
    }
    if (!isMultiConfig && buildConfig) {
      args.push(`-DCMAKE_BUILD_TYPE=${buildConfig}`);
    }
    if (installPrefix) {
      args.push(`-DCMAKE_INSTALL_PREFIX=${installPrefix}`);
    }
    if (cargoExecutable) {
      args.push(`-DCARGO_EXECUTABLE=${cargoExecutable}`);
    }
    args.push(`-DPERFECTHASH_ENABLE_NATIVE_ARCH=${enableNativeArch ? "ON" : "OFF"}`);
    args.push(`-DPERFECTHASH_ENABLE_TESTS=${enableTests ? "ON" : "OFF"}`);
    args.push(`-DPERFECTHASH_ENABLE_INSTALL=${enableInstall ? "ON" : "OFF"}`);
    args.push(`-DPERFECTHASH_ENABLE_PENTER=${enablePenter ? "ON" : "OFF"}`);
    args.push(`-DPERFECTHASH_USE_CUDA=${enableCuda ? "ON" : "OFF"}`);
    if (enableCuda && cudaArch) {
      args.push(`-DCMAKE_CUDA_ARCHITECTURES=${cudaArch}`);
    }
    return args;
  }, [
    sourceDir,
    resetBeforeConfigure,
    profile,
    restoreDefaults,
    enableGBench,
    buildDir,
    generator,
    isMultiConfig,
    buildConfig,
    installPrefix,
    cargoExecutable,
    enableNativeArch,
    enableTests,
    enableInstall,
    enableCuda,
    enablePenter,
    cudaArch
  ]);

  const buildArgs = useMemo(() => {
    const args = ["--build", buildDir];
    if (buildConfig) {
      args.push("--config", buildConfig);
    }
    if (buildTarget) {
      args.push("--target", buildTarget);
    }
    if (buildParallel) {
      args.push("--parallel", buildParallel);
    }
    if (cleanFirst) {
      args.push("--clean-first");
    }
    return args;
  }, [buildDir, buildConfig, buildTarget, buildParallel, cleanFirst]);

  const installArgs = useMemo(() => {
    const args = ["--install", buildDir];
    if (buildConfig) {
      args.push("--config", buildConfig);
    }
    if (installPrefix) {
      args.push("--prefix", installPrefix);
    }
    if (installComponent) {
      args.push("--component", installComponent);
    }
    return args;
  }, [buildDir, buildConfig, installPrefix, installComponent]);

  const handleConfigure = async () => {
    setActionStatus("");
    try {
      await startSession({
        title: "CMake configure",
        command: "cmake",
        args: configureArgs,
        section: "configure"
      });
    } catch (error) {
      setActionStatus(error.message);
    }
  };

  const handleBuild = async () => {
    setActionStatus("");
    try {
      await startSession({
        title: "CMake build",
        command: "cmake",
        args: buildArgs,
        section: "build"
      });
    } catch (error) {
      setActionStatus(error.message);
    }
  };

  const handleInstall = async () => {
    setActionStatus("");
    try {
      await startSession({
        title: "CMake install",
        command: "cmake",
        args: installArgs,
        section: "install"
      });
    } catch (error) {
      setActionStatus(error.message);
    }
  };

  return (
    <div className="stack">
      <section className="panel" style={{ "--stagger": 1 }}>
        <p className="eyebrow">Developer / Build</p>
        <h2>Build the core libraries</h2>
        <p>
          Configure and build with CMake. Pick a generator, build type, and
          common PerfectHash options before compiling or installing.
        </p>
        {platformError && (
          <p className="status">
            {platformError}{" "}
            <button type="button" className="button ghost" onClick={retryPlatform}>
              Retry connection
            </button>
          </p>
        )}
        {actionStatus && <p className="status">{actionStatus}</p>}
      </section>

      <section className="panel env-row" style={{ "--stagger": 2 }}>
        <div className="env-row-header">
          <div>
            <h3>CMake configure</h3>
            <p>Generate the build directory with the selected options.</p>
          </div>
          <button
            type="button"
            className="button"
            disabled={busy}
            onClick={handleConfigure}
          >
            Configure
          </button>
        </div>
        <div className="form-grid">
          <label>
            Source directory
            <input
              type="text"
              value={sourceDir}
              onChange={(event) => setSourceDir(event.target.value)}
            />
          </label>
          <label>
            Build directory
            <input
              type="text"
              value={buildDir}
              onChange={(event) => setBuildDir(event.target.value)}
            />
          </label>
          <label>
            Generator
            <select
              value={generator}
              onChange={(event) => updateSettings({ generator: event.target.value })}
            >
              {generatorOptions.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Build type
            <select
              value={buildConfig}
              onChange={(event) => setBuildConfig(event.target.value)}
              disabled={isMultiConfig}
            >
              {buildTypes.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
          </label>
          <label>
            Build profile
            <select value={profile} onChange={(event) => {
              const next = event.target.value;
              updateSettings({ profile: next, restoreDefaults: next === "full" });
            }}>
              <option value="full">Full (includes CLI tools)</option>
              <option value="online-rawdog-jit">Online · RawDog JIT</option>
              <option value="online-llvm-jit">Online · LLVM JIT</option>
              <option value="online-rawdog-and-llvm-jit">Online · Both JITs</option>
            </select>
          </label>
          <label>
            Fresh CMake cache (3.24+)
            <select
              value={resetBeforeConfigure ? "yes" : "no"}
              onChange={(event) => setResetBeforeConfigure(event.target.value === "yes")}
            >
              <option value="no">No</option>
              <option value="yes">Yes</option>
            </select>
          </label>
          <label>
            Install prefix preset
            <select
              value=""
              onChange={(event) => {
                if (event.target.value) {
                  setInstallPrefix(event.target.value);
                }
              }}
            >
              <option value="">Select preset</option>
              <option value="./install">./install</option>
              <option value="/usr/local">/usr/local</option>
              <option value="/opt">/opt</option>
              <option value="/usr">/usr</option>
            </select>
          </label>
          <label>
            Install prefix
            <input
              type="text"
              placeholder="/usr/local"
              value={installPrefix}
              onChange={(event) => setInstallPrefix(event.target.value)}
            />
          </label>
          <label>
            Cargo executable
            <input
              type="text"
              placeholder="cargo"
              value={cargoExecutable}
              onChange={(event) => setCargoExecutable(event.target.value)}
            />
          </label>
          <label>
            CUDA architectures
            <input
              type="text"
              placeholder="89"
              value={cudaArch}
              onChange={(event) => setCudaArch(event.target.value)}
              disabled={!enableCuda}
            />
          </label>
        </div>

        <p className="status">
          Each build directory remembers its generator and profile. Full builds include the
          Create and Bulk Create executables. Online profiles omit both.
        </p>
        {isMultiConfig && (
          <p className="status">
            Multi-config generator selected. Build type is chosen at build time.
          </p>
        )}

        <div className="flag-grid">
          {profile === "full" && !resetBeforeConfigure && (
            <label className="flag-item">
              <input
                type="checkbox"
                checked={restoreDefaults}
                onChange={(event) => updateSettings({ restoreDefaults: event.target.checked })}
              />
              <span className="flag-label">
                <span className="flag-title">Restore Full defaults</span>
                <span className="flag-description">
                  Reset cached LLVM, RawDog JIT and embedded error string options.
                </span>
              </span>
            </label>
          )}
          <label className="flag-item">
            <input
              type="checkbox"
              checked={enableNativeArch}
              onChange={(event) => setEnableNativeArch(event.target.checked)}
            />
            <span className="flag-label">
              <span className="flag-title">Enable native arch</span>
              <span className="flag-description">Adds -march=native when supported.</span>
            </span>
          </label>
          <label className="flag-item">
            <input
              type="checkbox"
              checked={enableTests}
              onChange={(event) => setEnableTests(event.target.checked)}
            />
            <span className="flag-label">
              <span className="flag-title">Enable tests</span>
              <span className="flag-description">Build the test targets.</span>
            </span>
          </label>
          <label className="flag-item">
            <input
              type="checkbox"
              checked={enableTests && enableGBench}
              disabled={!enableTests}
              onChange={(event) => setEnableGBench(event.target.checked)}
            />
            <span className="flag-label">
              <span className="flag-title">Google Benchmark suites</span>
              <span className="flag-description">Include in perfecthash_benchmarks with tests enabled.</span>
            </span>
          </label>
          <label className="flag-item">
            <input
              type="checkbox"
              checked={enableInstall}
              onChange={(event) => setEnableInstall(event.target.checked)}
            />
            <span className="flag-label">
              <span className="flag-title">Enable install rules</span>
              <span className="flag-description">Include install targets.</span>
            </span>
          </label>
          <label className="flag-item">
            <input
              type="checkbox"
              checked={enableCuda}
              onChange={(event) => setEnableCuda(event.target.checked)}
            />
            <span className="flag-label">
              <span className="flag-title">Enable CUDA</span>
              <span className="flag-description">Build CUDA support when available.</span>
            </span>
          </label>
          <label className="flag-item">
            <input
              type="checkbox"
              checked={enablePenter}
              onChange={(event) => setEnablePenter(event.target.checked)}
            />
            <span className="flag-label">
              <span className="flag-title">Enable Penter</span>
              <span className="flag-description">Include FunctionHook support.</span>
            </span>
          </label>
        </div>

        <pre className="command-preview">
          {formatCommand("cmake", configureArgs, windows)}
        </pre>

        {terminalProps.session?.section === "configure" && (
          <TerminalSession key={terminalProps.session.id} {...terminalProps} />
        )}
      </section>

      <section className="panel env-row" style={{ "--stagger": 3 }}>
        <div className="env-row-header">
          <div>
            <h3>CMake build</h3>
            <p>Build the selected configuration.</p>
          </div>
          <button
            type="button"
            className="button"
            disabled={busy}
            onClick={handleBuild}
          >
            Build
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
              disabled={!isMultiConfig}
            >
              {buildTypes.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
          </label>
          <label>
            Target (optional)
            <input
              type="text"
              placeholder="all"
              value={buildTarget}
              onChange={(event) => setBuildTarget(event.target.value)}
            />
          </label>
          <label>
            Parallel jobs
            <input
              type="number"
              min="1"
              placeholder="8"
              value={buildParallel}
              onChange={(event) => setBuildParallel(event.target.value)}
            />
          </label>
          <label>
            Clean first
            <div className="mode-toggle">
              <button
                type="button"
                className={cleanFirst ? "toggle active" : "toggle"}
                onClick={() => setCleanFirst(true)}
              >
                Yes
              </button>
              <button
                type="button"
                className={!cleanFirst ? "toggle active" : "toggle"}
                onClick={() => setCleanFirst(false)}
              >
                No
              </button>
            </div>
          </label>
        </div>
        <pre className="command-preview">
          {formatCommand("cmake", buildArgs, windows)}
        </pre>

        {terminalProps.session?.section === "build" && (
          <TerminalSession key={terminalProps.session.id} {...terminalProps} />
        )}
      </section>

      <section className="panel env-row" style={{ "--stagger": 4 }}>
        <div className="env-row-header">
          <div>
            <h3>CMake install</h3>
            <p>Install artifacts to the configured prefix.</p>
          </div>
          <button
            type="button"
            className="button"
            disabled={busy}
            onClick={handleInstall}
          >
            Install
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
              disabled={!isMultiConfig}
            >
              {buildTypes.map((type) => (
                <option key={type} value={type}>
                  {type}
                </option>
              ))}
            </select>
          </label>
          <label>
            Install prefix override
            <input
              type="text"
              placeholder="/usr/local"
              value={installPrefix}
              onChange={(event) => setInstallPrefix(event.target.value)}
            />
          </label>
          <label>
            Component
            <input
              type="text"
              placeholder=""
              value={installComponent}
              onChange={(event) => setInstallComponent(event.target.value)}
            />
          </label>
        </div>
        <pre className="command-preview">
          {formatCommand("cmake", installArgs, windows)}
        </pre>

        {terminalProps.session?.section === "install" && (
          <TerminalSession key={terminalProps.session.id} {...terminalProps} />
        )}
      </section>

      <section className="panel" style={{ "--stagger": 5 }}>
        <h3>Agent companion</h3>
        <p>
          Build guidance for automation lives in
          <code>skills/improved-ui/SKILL.md</code>.
        </p>
      </section>
    </div>
  );
}
