import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App.jsx";
import { buildDirectoryKey, formatCommand } from "./command.js";
import { createCommand, defaults } from "./pages/user/createCommand.js";

const renderApp = (initialEntry) => {
  const router = createMemoryRouter([{ path: "*", element: <App /> }], {
    initialEntries: [initialEntry]
  });
  return render(<RouterProvider router={router} />);
};

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("PerfectHash UI", () => {
  it("quotes assignment-like programs and compares Windows build directories", () => {
    expect(formatCommand("dir=one/bin/PerfectHashCreate", ["./keys"]))
      .toBe("'dir=one/bin/PerfectHashCreate' ./keys");
    expect(buildDirectoryKey("C:\\Work\\Build", true)).toBe(buildDirectoryKey("c:/work/build/", true));
    expect(buildDirectoryKey("Build", false)).not.toBe(buildDirectoryKey("build", false));
  });

  it("keeps native paths usable with a POSIX command preview", () => {
    const form = { ...defaults, shell: "posix", keys: "sample.keys", output: "/tmp" };
    expect(createCommand(form).args.slice(0, 2)).toEqual(["./sample.keys", "/./tmp"]);
    expect(createCommand({ ...form, keys: "keys//sample.keys" }).args[0]).toBe("keys/sample.keys");
    expect(createCommand({ ...form, shell: "powershell", output: "C:\\" }).error).toMatch(/drive root/);
    expect(createCommand({ ...form, output: "/" }).args[1]).toBe("/./.");
    const keys = String.raw`C:\data\sample.keys`;
    const output = String.raw`\\server\share`;
    expect(createCommand({ ...form, keys, output }).args.slice(0, 2)).toEqual([keys, output]);
  });

  it("delegates binary filename inference and fallback to the CLI", () => {
    for (const keys of ["K8.keys", "K16.keys", "K32.keys", "K64.keys", "sample16.bin",
                        "HologramWorld-31016.keys", "other.keys"]) {
      const command = createCommand({ ...defaults, keys, width: "infer" });
      expect(command.error).toBe("");
      expect(command.args).toContain("--TryInferKeySizeFromKeysFilename");
      expect(command.preview).not.toContain("--KeySizeInBytes");
    }
  });

  it("applies automatic text sizing only to bulk scans with --TextKeys", () => {
    const form = { ...defaults, mode: "bulk", keys: "keys.txt", width: "infer" };
    expect(createCommand(form).args).toContain("--TryInferKeySizeFromKeysFilename");
    const scan = { ...form, extra: "--TextKeys" };
    expect(createCommand(scan).args).toContain("--TextKeys");
    expect(createCommand(scan).preview).not.toContain("KeySize");
    expect(createCommand({ ...scan, width: "32" }).args).toContain("--KeySizeInBytes=4");
    const lower = createCommand({ ...form, extra: "--textkeys" });
    expect(lower.args).toEqual(createCommand(scan).args);
    expect(lower.text).toBe(true);
    expect(lower.canSkipVerification).toBe(false);
  });

  it("skips verification only while the selected input is 32-bit binary", async () => {
    renderApp("/user/create");
    const user = userEvent.setup();
    const keys = screen.getByLabelText("Keys path");
    const preview = screen.getByTestId("command-preview");
    const skip = "Skip verification of presorted keys";
    await user.click(screen.getByText("Advanced options"));
    await user.type(keys, "sample.keys");
    await user.click(screen.getByLabelText(skip));
    expect(preview).toHaveTextContent("--SkipKeysVerification");

    await user.clear(keys);
    await user.type(keys, "sample.TxT");
    expect(screen.queryByLabelText(skip)).not.toBeInTheDocument();
    expect(preview).not.toHaveTextContent("--SkipKeysVerification");

    await user.clear(keys);
    await user.type(keys, "sample.keys");
    expect(screen.getByLabelText(skip)).toBeChecked();
    expect(preview).toHaveTextContent("--SkipKeysVerification");
    await user.selectOptions(screen.getByLabelText("Key width"), "64");
    expect(screen.queryByLabelText(skip)).not.toBeInTheDocument();
    expect(preview).not.toHaveTextContent("--SkipKeysVerification");
  });

  it("defaults to a Windows Release build when storage is blocked", () => {
    vi.spyOn(window, "localStorage", "get").mockImplementation(() => {
      throw new Error("Storage blocked");
    });
    const form = { ...defaults, shell: "powershell" };
    expect(createCommand(form).executable).toBe("build/bin/Release/PerfectHashCreate.exe");
    expect(createCommand({ ...form, extra: "--Example=1.2" }).preview)
      .toContain("'--Example=1.2'");
  });

  it("defaults to a native 64-bit hash when inputs may need it and honors explicit choices", () => {
    const form = { ...defaults, keys: "sample.keys" };
    expect(createCommand(form).args[3]).toBe("XorShiftMultiplyRX");
    for (const input of [{ width: "64" }, { width: "infer" }, { keys: "keys.txt" },
                         { extra: "--KeySizeInBytes=8 --DisableImplicitKeyDownsizing" },
                         { keys: "sample64.keys", extra: "--TryInferKeySizeFromKeysFilename" },
                         { mode: "bulk", extra: "--TextKeys" }]) {
      expect(createCommand({ ...form, ...input }).args[3]).toBe("MultiplyShiftRX");
      expect(createCommand({ ...form, ...input, hash: "MultiplyShiftR" }).args[3]).toBe("MultiplyShiftR");
    }
  });

  it("keeps the first-solution limit separate from ranked attempts at fixed geometry", () => {
    const form = { ...defaults, keys: "sample.keys", tableElements: "65536" };
    expect(createCommand(form).args.slice(6)).toEqual(["--MaxSolveAttempts=128", "--TableElements=65536"]);
    expect(createCommand({ ...form, maxSolveAttempts: "" }).args.slice(6)).toEqual(["--TableElements=65536"]);
    expect(createCommand({ ...form, objective: "HighestScore", attempts: "24" }).args.slice(6))
      .toEqual(["--FindBestGraph", "--BestCoverageType=HighestScore", "--FixedAttempts=24", "--TableElements=65536"]);
    for (const value of ["0", "-1", "1.5", "4294967296"]) {
      expect(createCommand({ ...form, maxSolveAttempts: value }).error).toMatch(/Max solve attempts/);
      expect(createCommand({ ...form, tableElements: value }).error).toMatch(/Table elements/);
    }
    expect(createCommand({ ...form, tableElements: "65152" }).error).toMatch(/power of two/);
    const fast = { ...form, graph: "--UseFastRange", tableElements: "65152" };
    expect(createCommand(fast).error).toBe("");
    expect(createCommand({ ...fast, tableElements: "65151" }).error).toMatch(/multiple/);
    const partialLine = { ...fast, tableElements: "65120" };
    expect(createCommand(partialLine).error).toMatch(/multiple of 64/);
    expect(createCommand({ ...partialLine, extra: "--DoNotTryUseHash16Impl" }).error).toBe("");
    expect(createCommand({ ...fast, tableElements: "131104" }).error).toBe("");
    const subset = "--FindBestGraph --BestCoverageType=LowestNumberOfCacheLinesUsedByKeysSubset " +
      "--KeysSubset=1,2 --FixedAttempts=32";
    expect(createCommand({ ...partialLine, maxSolveAttempts: "", extra: subset }).error).toBe("");
    expect(createCommand({ ...partialLine, extra: "--GraphImpl=1" }).error).toMatch(/multiple of 64/);
  });

  it("routes to the create page by default", () => {
    renderApp("/");
    expect(
      screen.getByRole("heading", { name: /Create perfect hash command/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "User" })).toBeInTheDocument();
  });

  it("renders developer sub-navigation", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        Promise.resolve({
          ok: true,
          json: () =>
            Promise.resolve({
              platform: "linux",
              platformLabel: "Linux",
              arch: "x86_64",
              rootDir: "/tmp",
              install: null
            })
        })
      )
    );
    renderApp("/developer/build");
    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalled();
    });
    expect(
      screen.getByRole("heading", { name: /Build the core libraries/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Environment" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Build" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Test" })).toBeInTheDocument();
  });

  it("updates the command preview", async () => {
    renderApp("/user/create");
    const user = userEvent.setup();
    const keysInput = screen.getByLabelText(/Keys path/i);
    await user.clear(keysInput);
    await user.type(keysInput, "/tmp/example.keys");
    await user.click(screen.getByRole("button", { name: "Bulk Create" }));

    const preview = screen.getByTestId("command-preview");
    expect(preview).toHaveTextContent("/tmp/example.keys");
    expect(preview).toHaveTextContent("PerfectHashBulkCreate");
  });

  it("disables run locally when required fields are missing", () => {
    renderApp("/user/create");
    const runButton = screen.getByRole("button", { name: "Run locally" });
    expect(runButton).toBeDisabled();
  });
});

describe("Create command controls", () => {
  const platformResponse = (platform) => ({ ok: true, json: async () => ({ platform }) });

  it("keeps copying available when detection fails and checks the retried platform", async () => {
    const fetch = vi.fn()
      .mockRejectedValueOnce(new Error("Offline"))
      .mockResolvedValueOnce(platformResponse("win32"));
    vi.stubGlobal("fetch", fetch);
    renderApp("/user/create");
    const user = userEvent.setup();
    const run = screen.getByRole("button", { name: "Run locally" });
    await user.type(screen.getByLabelText("Keys path"), "sample.keys");
    await user.selectOptions(screen.getByLabelText("Command shell"), "posix");
    expect(run).toBeDisabled();
    expect(screen.getByRole("button", { name: "Copy command" })).toBeEnabled();
    await user.click(screen.getByRole("button", { name: "Retry platform detection" }));
    expect(await screen.findByText(/Preview only/)).toBeVisible();
    expect(run).toBeDisabled();
    await user.selectOptions(screen.getByLabelText("Command shell"), "powershell");
    expect(run).toBeEnabled();
    expect(fetch.mock.calls.map(([url]) => url)).toEqual(["/api/platform", "/api/platform"]);
  });

  it("allows a custom Create endpoint when the local platform is unavailable", async () => {
    vi.stubEnv("VITE_RUNNER_URL", "/custom/run");
    const fetch = vi.fn()
      .mockResolvedValueOnce({ ok: false })
      .mockResolvedValueOnce({ ok: true, json: async () => ({ exitCode: 0, durationMs: 42 }) });
    vi.stubGlobal("fetch", fetch);
    renderApp("/user/create");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Keys path"), "sample.keys");
    await user.click(screen.getByRole("button", { name: "Run locally" }));
    expect(await screen.findByText(/Process exit code 0/)).toBeVisible();
    expect(fetch).toHaveBeenLastCalledWith("/custom/run", expect.objectContaining({ method: "POST" }));
  });

  it.each(["disconnect", "gateway", "malformed"])("guards the writer after a %s response", async (failure) => {
    const fetch = vi.fn().mockResolvedValueOnce(platformResponse("linux"));
    if (failure === "disconnect") {
      fetch.mockRejectedValueOnce(new Error("Disconnected"));
    } else {
      fetch.mockResolvedValueOnce({
        ok: failure === "malformed",
        status: failure === "malformed" ? 200 : 504,
        json: async () => ({ error: "No result" })
      });
    }
    vi.stubGlobal("fetch", fetch);
    renderApp("/user/create");
    const user = userEvent.setup();
    const run = screen.getByRole("button", { name: "Run locally" });
    await user.type(screen.getByLabelText("Keys path"), "sample.keys");
    await user.click(run);
    expect(await screen.findByRole("alert")).toHaveTextContent("The command may still be running");
    expect(run).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reset defaults" })).toBeDisabled();
    await user.click(run);
    expect(fetch).toHaveBeenCalledTimes(2);
    await user.click(screen.getByRole("button", { name: "I verified it stopped" }));
    expect(run).toBeEnabled();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("distinguishes automatic text sizing from every explicit input width", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(platformResponse("linux")));
    renderApp("/user/create");
    const user = userEvent.setup();
    const preview = screen.getByTestId("command-preview");
    const width = screen.getByLabelText("Key width");
    await user.selectOptions(width, "infer");
    await user.type(screen.getByLabelText("Keys path"), "K16.TxT");
    expect(width).toHaveValue("auto");
    expect(preview).not.toHaveTextContent("KeySize");
    for (const [bits, bytes] of [["8", 1], ["16", 2], ["32", 4], ["64", 8]]) {
      await user.selectOptions(width, bits);
      expect(preview).toHaveTextContent("--KeySizeInBytes=" + bytes);
      expect(preview).not.toHaveTextContent("TryInferKeySize");
    }
    await user.selectOptions(width, "auto");
    expect(preview).not.toHaveTextContent("KeySize");
  });

  it("keeps the sample at 32 bits and validates incompatible options", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(platformResponse("linux")));
    renderApp("/user/create");
    const user = userEvent.setup();
    const preview = screen.getByTestId("command-preview");
    const run = screen.getByRole("button", { name: "Run locally" });
    await user.type(screen.getByLabelText("Keys path"), "keys/HologramWorld-31016.keys");
    expect(run).toBeEnabled();
    expect(preview).not.toHaveTextContent("TryInferKeySize");
    await user.selectOptions(screen.getByLabelText("Key width"), "infer");
    expect(run).toBeEnabled();
    expect(preview).toHaveTextContent("--TryInferKeySizeFromKeysFilename");
    await user.selectOptions(screen.getByLabelText("Key width"), "64");
    expect(preview).toHaveTextContent("--KeySizeInBytes=8");
    await user.selectOptions(screen.getByLabelText("Command shell"), "powershell");
    await user.click(screen.getByLabelText(/Compile outputs/));
    expect(preview).toHaveTextContent("--Compile");
    await user.selectOptions(screen.getByLabelText("Command shell"), "posix");
    expect(preview).not.toHaveTextContent("--Compile");
    await user.selectOptions(screen.getByLabelText("Command shell"), "powershell");
    await user.selectOptions(screen.getByLabelText("Artifacts"), "--BinaryOnly");
    expect(preview).toHaveTextContent("--BinaryOnly");
    expect(preview).not.toHaveTextContent("--Compile");
    await user.selectOptions(screen.getByLabelText("Artifacts"), "--NoFileIo");
    expect(preview).not.toHaveTextContent("--BinaryOnly");
    expect(preview).not.toHaveTextContent("--DisableCsvOutputFile");
    await user.click(screen.getByLabelText("Disable CSV output"));
    expect(preview).toHaveTextContent("--NoFileIo --DisableCsvOutputFile");
    await user.click(screen.getByRole("button", { name: "Reset defaults" }));
    expect(run).toBeDisabled();
    expect(preview).toHaveTextContent("And 8 --MaxSolveAttempts=128");
  });

  it("builds a bounded CUDA search and sends raw argv", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(platformResponse("linux")));
    renderApp("/user/create");
    const user = userEvent.setup();
    const run = screen.getByRole("button", { name: "Run locally" });
    await user.selectOptions(screen.getByLabelText("Command shell"), "posix");
    await user.type(screen.getByLabelText("Keys path"), "my keys/example.keys");
    await user.selectOptions(screen.getByLabelText("Search objective"), "HighestHardwareLocalityScore");
    await user.selectOptions(screen.getByLabelText("Algorithm"), "Chm02");
    const objective = screen.getByLabelText("Search objective");
    expect(objective).toHaveValue("HighestScore");
    await user.selectOptions(objective, "HighestGpuSectorScore");
    await user.selectOptions(screen.getByLabelText("Graph layout"), "--UseFastRange");
    const workers = screen.getByLabelText("CUDA workers");
    await user.clear(workers);
    await user.type(workers, "9");
    expect(run).toBeDisabled();
    await user.clear(workers);
    await user.type(workers, "1");
    await user.click(screen.getByText("Advanced options"));
    await user.type(screen.getByLabelText("Extra arguments"), '--CuDevices="0"');
    expect(screen.getByTestId("command-preview")).toHaveTextContent(
      "'my keys/example.keys' ./out Chm02 XorShiftMultiplyRX And 8 --UseFastRange --CuConcurrency=1"
    );
    const fetch = vi.fn().mockResolvedValue({
      ok: true, json: async () => ({ exitCode: 0, durationMs: 42 })
    });
    vi.stubGlobal("fetch", fetch);
    await user.click(run);
    expect(JSON.parse(fetch.mock.calls[0][1].body).args).toEqual([
      "my keys/example.keys", "./out", "Chm02", "XorShiftMultiplyRX", "And", "8",
      "--UseFastRange", "--CuConcurrency=1", "--FindBestGraph",
      "--BestCoverageType=HighestGpuSectorScore", "--FixedAttempts=128", "--CuDevices=0"
    ]);
    await user.selectOptions(screen.getByLabelText("Algorithm"), "Chm01");
    expect(screen.getByTestId("command-preview")).not.toHaveTextContent("--CuConcurrency");
  });

  it("quotes Windows paths and rejects incomplete arguments or invalid counts", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(platformResponse("win32")));
    renderApp("/user/create");
    const user = userEvent.setup();
    const run = screen.getByRole("button", { name: "Run locally" });
    await user.selectOptions(screen.getByLabelText("Command shell"), "powershell");
    await user.type(screen.getByLabelText(/Executable path/), "C:/Program Files/PerfectHashCreate.exe");
    await user.type(screen.getByLabelText("Keys path"), "D:/O'Brien/test.keys");
    expect(screen.getByTestId("command-preview")).toHaveTextContent(
      "& 'C:/Program Files/PerfectHashCreate.exe' " +
      "($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath('D:/O''Brien/test.keys')) " +
      "($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath('./out'))"
    );
    const total = screen.getByLabelText("Max concurrency");
    await user.clear(total);
    await user.type(total, "1.5");
    expect(run).toBeDisabled();
    await user.clear(total);
    await user.type(total, "0");
    expect(run).toBeEnabled();
    await user.click(screen.getByText("Advanced options"));
    await user.type(screen.getByLabelText("Extra arguments"), '--RngSeed="123');
    expect(run).toBeDisabled();
  });
});
