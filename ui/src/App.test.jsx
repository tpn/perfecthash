// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App.jsx";
import { buildDirectoryKey, formatCommand } from "./command.js";
import { coverageTypes, createCommand, defaults } from "./pages/user/createCommand.js";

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
    expect(preview).not.toHaveTextContent("--JsonOutput");
    await user.type(screen.getByLabelText(/JSONL output/), "results.jsonl");
    expect(preview).toHaveTextContent("--NoFileIo '--JsonOutput=results.jsonl'");
    await user.click(screen.getByRole("button", { name: "Reset defaults" }));
    expect(run).toBeDisabled();
    expect(preview).toHaveTextContent("And 8 --MaxSolveAttempts=128");
    expect(preview).not.toHaveTextContent("--JsonOutput");
  });

  it("validates JSONL output from the form and Extra arguments together", () => {
    for (const mode of ["create", "bulk"]) {
      const form = { ...defaults, mode, keys: mode === "bulk" ? "keys/" : "sample.keys" };
      for (const jsonOutput of ["-", "out/report.jsonl"]) {
        const command = createCommand({ ...form, jsonOutput });
        expect(command.error).toBe("");
        expect(command.args.at(-1)).toBe("--JsonOutput=" + jsonOutput);
        const extra = "--jsonoutput=" + jsonOutput;
        expect(createCommand({ ...form, extra }).args).toEqual(command.args);
        expect(createCommand({ ...form, jsonOutput, extra }).error).toMatch(/only once/);
      }
      for (const jsonOutput of [" ", "bad path", "bad\npath", "bad\rpath"]) {
        expect(createCommand({ ...form, jsonOutput }).error).toMatch(/JsonOutput/);
        expect(createCommand({ ...form, extra: `--JsonOutput="${jsonOutput}"` }).error).toMatch(/JsonOutput/);
        expect(createCommand({ ...form, extra: `--JsonOutput=${jsonOutput}` }).error).toMatch(/JsonOutput/);
      }
      expect(createCommand({ ...form, extra: "--JsonOutput=out.jsonl --Quiet" }).error).toBe("");
      for (const extra of ["--JsonOutput", "--JsonOutput=", '--jsonoutput=""']) {
        expect(createCommand({ ...form, extra }).error).toMatch(/JsonOutput/);
      }
    }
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
    expect(objective).toHaveValue("HighestHardwareLocalityScore");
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

  it("ranks endpoint reads on both algorithms and validates probe subsets", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(platformResponse("linux")));
    renderApp("/user/create");
    const user = userEvent.setup();
    const preview = screen.getByTestId("command-preview");
    const run = screen.getByRole("button", { name: "Run locally" });
    const objective = screen.getByLabelText("Search objective");
    await user.type(screen.getByLabelText("Keys path"), "sample.keys");
    for (const algorithm of ["Chm01", "Chm02"]) {
      await user.selectOptions(screen.getByLabelText("Algorithm"), algorithm);
      for (const metric of ["WindowedEndpointPages", "EndpointReadConcentration", "SimulatedDtlbMisses"]) {
        for (const direction of ["Highest", "Lowest"]) {
          await user.selectOptions(objective, direction + metric);
          expect(preview).toHaveTextContent("--FindBestGraph --BestCoverageType=" + direction + metric);
          expect(run).toBeEnabled();
        }
      }
    }
    const entries = screen.getByLabelText("Simulated data TLB entries");
    await user.type(entries, "257");
    expect(run).toBeDisabled();
    await user.clear(entries);
    await user.type(entries, "256");
    expect(preview).toHaveTextContent("--BestCoverageDtlbEntries=256");
    expect(run).toBeEnabled();

    await user.selectOptions(objective, "LowestGpuSectorsThenCacheLines");
    expect(preview).not.toHaveTextContent("--BestCoverageDtlbEntries");
    expect(run).toBeDisabled();
    expect(screen.getByRole("button", { name: "Copy command" })).toBeDisabled();
    await user.type(screen.getByLabelText("Keys subset"), "0, 1, 10");
    expect(preview).toHaveTextContent("--KeysSubset=0,1,10");
    expect(run).toBeEnabled();
    await user.click(screen.getByRole("button", { name: "Bulk Create" }));
    expect(screen.queryByLabelText("Keys subset")).not.toBeInTheDocument();
    expect(preview).not.toHaveTextContent(/KeysSubset|LowestGpuSectorsThenCacheLines/);
    expect(run).toBeEnabled();
  });

  it("switches CPU tuning between default, explicit and score shortlists", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(platformResponse("linux")));
    renderApp("/user/create");
    const user = userEvent.setup();
    const preview = screen.getByTestId("command-preview");
    const tuning = screen.getByLabelText("CPU tuning");
    const objective = screen.getByLabelText("Search objective");
    await user.type(screen.getByLabelText("Keys path"), "sample.keys");
    await user.selectOptions(tuning, "--TuneBestGraph");
    expect(preview).toHaveTextContent(
      "--FindBestGraph --TuneBestGraph --TuneBestGraphOrder=Auto --BestGraphShortlistCount=3 --MaxAttempts=128"
    );
    expect(preview).not.toHaveTextContent(/MaxSolveAttempts|FixedAttempts|BestCoverageType/);
    const count = screen.getByLabelText("Shortlist size");
    await user.selectOptions(count, "5");
    await user.selectOptions(screen.getByLabelText("Probe order"), "Sorted");
    await user.selectOptions(objective, "LowestWindowedEndpointPages");
    await user.selectOptions(screen.getByLabelText("Hash function"), "MultiplyShiftRX");
    await user.click(screen.getByLabelText(/key delta pre-filter/));
    expect(preview).toHaveTextContent("--TuneBestGraphOrder=Sorted --BestGraphShortlistCount=5");
    expect(preview).toHaveTextContent("--UseKeyDeltaPreFilter");
    await user.selectOptions(tuning, "--TuneBestGraphWithScore");
    expect(count).toBeDisabled();
    expect(count).toHaveValue("3");
    expect(objective).toHaveValue("");
    expect(preview).toHaveTextContent("--TuneBestGraphWithScore");
    await user.selectOptions(objective, "LowestWindowedEndpointCacheLines");
    expect(preview).toHaveTextContent("--BestCoverageType=LowestWindowedEndpointCacheLines");
    await user.selectOptions(screen.getByLabelText("Algorithm"), "Chm02");
    expect(screen.queryByLabelText("CPU tuning")).not.toBeInTheDocument();
    expect(preview).not.toHaveTextContent(/TuneBestGraph|BestGraphShortlistCount|UseKeyDeltaPreFilter/);
    expect(preview).toHaveTextContent("--FixedAttempts=128");
  });

  it("requires a complete ranking request in Extra arguments", () => {
    const form = { ...defaults, keys: "sample.keys", maxSolveAttempts: "" };
    const error = (extra) => createCommand({ ...form, extra }).error;
    for (const option of ["--BestCoverageType=HighestRank", "--BestCoverageAttempts=1",
                          "--BestCoverageDtlbEntries=16", "--MaxNumberOfEqualBestGraphs=1",
                          "--MinNumberOfKeysForFindBestGraph=1"]) {
      expect(error(option)).toMatch(/FindBestGraph/);
    }
    const search = "--FindBestGraph --BestCoverageType=HighestRank";
    expect(error("--FindBestGraph --FixedAttempts=8")).toMatch(/BestCoverageType/);
    for (const limit of ["", " --MaxAttempts=10", " --MaxSolveTimeInSeconds=1"]) {
      expect(error(search + limit)).toMatch(/FixedAttempts/);
    }
    expect(error("--BestCoverageTargetValue=0 " + search + " --FixedAttempts=8")).toMatch(/before/);
    expect(error(search + " --FixedAttempts=8 --BestCoverageTargetValue=0")).toBe("");
    expect(error(search + " --BestCoverageAttempts=1 --MaxAttempts=10")).toBe("");
    expect(error("--TuneBestGraph")).toBe("");
    expect(error("--TuneBestGraphWithScore")).toBe("");
  });

  it("requires an independent bound when a ranked search can stall", () => {
    const form = { ...defaults, keys: "sample.keys", maxSolveAttempts: "" };
    const search = "--findbestgraph --bestcoveragetype=HighestRank";
    const target = search + " --bestcoverageattempts=1 --bestcoveragetargetvalue=2";
    for (const mode of ["create", "bulk"]) {
      const error = (extra) => createCommand({ ...form, mode, extra }).error;
      for (const extra of [target, search + " --BestCoverageTargetValue=2", search + " --BestCoverageAttempts=2",
                           "--TuneBestGraph --TargetNumberOfSolutions=1", "--TuneBestGraph --MaxNumberOfEqualBestGraphs=2",
                           "--TuneBestGraphWithScore --BestCoverageAttempts=1"]) {
        expect(error(extra)).toMatch(/MaxAttempts/);
        expect(error(extra + " --MaxAttempts=64")).toBe("");
        expect(error(extra + " --MaxSolveTimeInSeconds=1")).toBe("");
      }
      for (const limit of ["--MaxSolveTimeInSeconds=0", "--MaxSolveTimeInSeconds=4294967296",
                           "--MaxAttempts=0x100000000", "--MaxAttempts=1.5", "--MaxAttempts=1x",
                           "--MaxAttempts=5 --maxattempts=6"]) {
        expect(error(target + " " + limit)).not.toBe("");
      }
    }
  });

  it("rejects stops overridden by fixed ranked attempts and preserves target values", () => {
    const form = { ...defaults, keys: "sample.keys", objective: "HighestScore" };
    for (const extra of ["--BestCoverageAttempts=1", "--MaxNumberOfEqualBestGraphs=2", "--TargetNumberOfSolutions=1"]) {
      expect(createCommand({ ...form, extra }).error).toMatch(/FixedAttempts/);
    }
    expect(createCommand({ ...form, extra: "--BestCoverageTargetValue=18446744073709551615" }).error).toBe("");
    for (const value of ["", "1.5", "-1", "18446744073709551616"]) {
      expect(createCommand({ ...form, extra: "--BestCoverageTargetValue=" + value }).error).toMatch(/TargetValue/);
    }
    const large = createCommand({ ...form, extra: "--BestCoverageTargetValue=+0X20000000000001" });
    expect(large.error).toBe("");
    expect(large.args.at(-1)).toBe("--BestCoverageTargetValue=9007199254740993");
    const narrow = { ...form, objective: "HighestNumberOfEmptyCacheLines" };
    expect(createCommand({ ...narrow, extra: "--BestCoverageTargetValue=0xffffffff" }).error).toBe("");
    expect(createCommand({ ...narrow, extra: "--BestCoverageTargetValue=0x100000000" }).error).toMatch(/TargetValue/);
    expect(createCommand({ ...form, objective: "HighestRank", extra: "--BestCoverageTargetValue=0.5" }).error).toBe("");
    expect(createCommand({ ...form, objective: "HighestRank", extra: "--BestCoverageTargetValue=NaN" }).error)
      .toMatch(/TargetValue/);
  });

  it("normalizes decimal targets for the native 18-digit parser and rejects underflow", () => {
    const form = { ...defaults, keys: "sample.keys", objective: "HighestRank" };
    const target = (value) => createCommand({ ...form, extra: "--BestCoverageTargetValue=" + value });
    for (const value of ["0000000000000000000.9", "0.0000000000000000009e18"]) {
      expect(target(value).error).toBe("");
      expect(target(value).args.at(-1)).toBe("--BestCoverageTargetValue=9e-1");
    }
    expect(target("0.00012345678901234567").args.at(-1)).toBe("--BestCoverageTargetValue=1.2345678901234567e-4");
    for (const value of ["1e-9999", "-1e-9999", "1e-309", "1.1e-308", "1e309"]) {
      expect(target(value).error).toMatch(/TargetValue/);
    }
    for (const value of ["1.1818181818181818", "90909090909090910e-18"]) {
      expect(target(value).args.at(-1)).toBe("--BestCoverageTargetValue=" + value);
    }
    expect(target("1.7976931348623158e308").args.at(-1)).toBe("--BestCoverageTargetValue=" + Number.MAX_VALUE);
    expect(target("1e-308").error).toBe("");
    expect(target("0e-9999").args.at(-1)).toBe("--BestCoverageTargetValue=0");
  });

  it("validates native integer literals before comparing limits and table alignment", () => {
    const form = { ...defaults, keys: "sample.keys", maxSolveAttempts: "" };
    const extra = "--TableElements=0x10000 --MinAttempts=0b11 --MaxAttempts=+0o10";
    const command = createCommand({ ...form, extra });
    expect(command.error).toBe("");
    expect(command.args.slice(-3)).toEqual(["--TableElements=65536", "--MinAttempts=3", "--MaxAttempts=8"]);
    for (const invalid of ["--MaxAttempts=0x", "--MaxAttempts=0b2", "--MaxAttempts=0o9",
                           "--MaxAttempts=0x0", "--MinAttempts=0x10 --MaxAttempts=15",
                           "--TableElements=0x10001", "--TableElements=0x100000000"]) {
      expect(createCommand({ ...form, extra: invalid }).error).not.toBe("");
    }
  });

  it("accounts for the minimum key count when a subset rule affects FastRange alignment", () => {
    const form = { ...defaults, keys: "small.keys", graph: "--UseFastRange", tableElements: "96",
      objective: "LowestGpuSectorsThenCacheLines", keysSubset: "1,2" };
    const minimum = "--MinNumberOfKeysForFindBestGraph=";
    expect(createCommand(form).error).toMatch(/multiple of 64/);
    expect(createCommand({ ...form, extra: minimum + "96" }).error).toMatch(/multiple of 64/);
    expect(createCommand({ ...form, extra: minimum + "1" }).error).toBe("");
    expect(createCommand({ ...form, extra: "--DoNotTryUseHash16Impl" }).error).toBe("");
    expect(createCommand({ ...form, tuning: "--TuneBestGraph" }).error).toBe("");
    expect(createCommand({ ...form, tuning: "--TuneBestGraph", extra: minimum + "512" }).error).toMatch(/64/);
  });

  it("distinguishes confirmed 64-bit keys from unresolved widths when downsizing is disabled", () => {
    const form = { ...defaults, keys: "HologramWorld-31016.keys", width: "infer", tuning: "--TuneBestGraph",
      extra: "--DisableImplicitKeyDownsizing" };
    for (const keys of [form.keys, "K32.keys", "K8.keys", "sample.txt"]) {
      expect(createCommand({ ...form, keys }).error).toBe("");
    }
    expect(createCommand({ ...form, mode: "bulk" }).error).toBe("");
    expect(createCommand({ ...form, keys: "K64.keys" }).error).toMatch(/32-bit/);
    expect(createCommand({ ...form, keys: "K64.keys", extra: "--SkipKeysVerification" }).error).toMatch(/32-bit/);
    const extra = form.extra + " --TryInferKeySizeFromKeysFilename";
    expect(createCommand({ ...form, keys: "K64.keys", width: "32", extra }).error).toMatch(/32-bit/);
    expect(createCommand({ ...form, keys: "K32.keys", width: "64", extra }).error).toBe("");
    expect(createCommand({ ...form, width: "auto", extra: form.extra + " --KeySizeInBytes=0x8" }).error)
      .toMatch(/32-bit/);
  });

  it("uses the original input width for key delta screening in both controls and Extra arguments", () => {
    const form = { ...defaults, keys: "K64.keys", hash: "MultiplyShiftRX", objective: "LowestWindowedEndpointPages" };
    for (const change of [{ width: "infer" }, { extra: "--TryInferKeySizeFromKeysFilename" }, { keys: "K.txt" },
                          { mode: "bulk", width: "infer" }, { mode: "bulk", extra: "--TextKeys" },
                          { extra: "--KeySizeInBytes=2" }, { width: "infer", keys: "K8.keys" }]) {
      expect(createCommand({ ...form, ...change }).canFilter).toBe(false);
      const extra = (change.extra || "") + " --UseKeyDeltaPreFilter";
      expect(createCommand({ ...form, ...change, extra }).error).toMatch(/Key delta/);
    }
    const extra = "--KeySizeInBytes=4 --UseKeyDeltaPreFilter";
    expect(createCommand({ ...form, keys: "K.txt", extra }).error).toBe("");
    expect(createCommand({ ...form, keys: "K32.keys", width: "infer", keyDelta: true }).args)
      .toContain("--UseKeyDeltaPreFilter");
  });

  it("validates native search constraints even with extra arguments", () => {
    const form = { ...defaults, keys: "sample.keys", objective: "LowestGpuSectorsThenCacheLines" };
    for (const keysSubset of ["", "1,0", "1,1", "1,,2", "1,", "-1", "1.2", "4294967296"]) {
      expect(createCommand({ ...form, keysSubset }).error).toMatch(/keys/i);
    }
    const subset = { ...form, keysSubset: "0,4294967295", graph: "--UseFastRange", tableElements: "65120" };
    expect(createCommand(subset).error).toBe("");
    expect(createCommand({ ...subset, objective: "HighestEndpointReadConcentration" }).error).toMatch(/64/);
    expect(createCommand({ ...form, mode: "bulk" }).error).toMatch(/only for Create/);
    expect(createCommand({ ...form, extra: "--KeysSubset=1,2" }).error).toBe("");
    const tune = { ...form, objective: "", tuning: "--TuneBestGraphWithScore", width: "64" };
    expect(createCommand(tune).error).toBe("");
    expect(createCommand({ ...tune, extra: "--DisableImplicitKeyDownsizing" }).error).toMatch(/32-bit/);
    expect(createCommand({ ...tune, algorithm: "Chm02" }).error).toMatch(/Chm01/);
    expect(createCommand({ ...tune, shortlist: "5" }).error).toMatch(/shortlist of 3/);
    expect(createCommand({ ...tune, objective: "HighestScore" }).error).toMatch(/windowed cache lines/);
    expect(createCommand({ ...tune, extra: "--MaxSolveAttempts=2" }).error).toMatch(/first-solution/);
    expect(createCommand({ ...tune, extra: "--FixedAttempts=2" }).error).toMatch(/fixed attempts/);
    for (const extra of ["--FixedAttempts=2", "--MaxAttempts=2"]) {
      expect(createCommand({ ...defaults, keys: "sample.keys", extra }).error).toMatch(/Max solve attempts/);
    }
  });

  it("rejects conflicting minimum attempts and unused probe subsets", () => {
    const form = { ...defaults, keys: "sample.keys", maxSolveAttempts: "", extra: "--MinAttempts=2" };
    expect(createCommand(form).error).toBe("");
    expect(createCommand({ ...form, objective: "HighestScore" }).error).toMatch(/MinAttempts/);
    expect(createCommand({ ...form, tuning: "--TuneBestGraph" }).error).toMatch(/MinAttempts/);
    expect(createCommand({ ...form, extra: "--FixedAttempts=5 --MinAttempts=2" }).error).toMatch(/MinAttempts/);
    const probes = { ...form, extra: "--KeysSubset=1,2" };
    expect(createCommand(probes).error).toMatch(/keys subset/);
    expect(createCommand({ ...probes, objective: "HighestGpuSectorScore" }).error).toMatch(/keys subset/);
    expect(createCommand({ ...probes, objective: "LowestWindowedEndpointPages" }).error).toBe("");
    expect(createCommand({ ...probes, objective: "HighestScore", tuning: "--TuneBestGraph" }).error).toBe("");
  });

  it("matches the native coverage types and preserves exact enum spelling", () => {
    const table = readFileSync("../include/PerfectHash/PerfectHash.h", "utf8")
      .split("#define LEGACY_BEST_COVERAGE_TYPE_TABLE(")[1].split("#define BEST_COVERAGE_TYPE_TABLE(")[0];
    const rows = table.matchAll(/\b(?:FIRST_|LAST_)?ENTRY\((\w+),\s*(Highest|Lowest)\s*,/g);
    const names = Array.from(rows, ([, metric, direction]) => direction + metric);
    expect(names).toHaveLength(79);
    expect(coverageTypes).toEqual(new Set(names));
    const form = { ...defaults, keys: "sample.keys" };
    const extra = "--usefastrange --fastrangeasymmetrypreset=Auto";
    expect(createCommand({ ...form, extra }).args.slice(-2))
      .toEqual(["--UseFastRange", "--FastRangeAsymmetryPreset=Auto"]);
    expect(createCommand({ ...form, extra: "--FastRangeAsymmetryPreset=auto" }).error).toMatch(/preset/);
    expect(createCommand({ ...form, tuning: "--TuneBestGraph", tuneOrder: "sorted" }).error).toMatch(/order/);
    expect(createCommand({ ...form, extra: "--BestCoverageType=highestscore" }).error).toMatch(/spelling/);
    expect(createCommand({ ...form, extra: "--BestCoverageType=highestrank --BestCoverageTargetValue=0.5" }).error)
      .toMatch(/spelling/);
    for (const flag of ["--KeysSubset", "--BestGraphShortlistCount", "--FastRangeBank1Ratio="]) {
      expect(createCommand({ ...form, extra: flag }).error).toMatch(/Supply a value/);
    }
    expect(createCommand({ ...form, extra: "--TuneBestGraph=false" }).error).toMatch(/takes no value/);
  });

  it("accepts only complete GraphImpl literals for implementations 1 through 3", () => {
    const command = (value) => createCommand({ ...defaults, keys: "K32.keys", extra: "--GraphImpl=" + value });
    for (const [literal, impl] of [["0x1", 1], ["0b10", 2], ["0o3", 3]]) {
      expect(command(literal).error).toBe("");
      expect(command(literal).args).toContain("--GraphImpl=" + impl);
    }
    for (const value of ["0", "4", "1x", "1.5", "0x100000001"]) {
      expect(command(value).error).not.toBe("");
    }
  });

  it("requires graph implementation 1 for the original seeded hash routines", () => {
    const original = "--DoNotHashAllKeysFirst --UseOriginalSeededHashRoutines";
    for (const mode of ["create", "bulk"]) {
      const form = { ...defaults, keys: "sample.keys", mode };
      const error = (extra) => createCommand({ ...form, extra }).error;
      for (const impl of ["", " --GraphImpl=2", " --GraphImpl=3"]) {
        expect(error(original + impl)).toMatch(/GraphImpl=1/);
      }
      expect(error(original + " --GraphImpl=1")).toBe("");
      expect(error("--GraphImpl=0x1 " + original)).toBe("");
      expect(error(original + " --GraphImpl=1 --HashAllKeysFirst")).toMatch(/HashAllKeysFirst/);
      expect(createCommand({ ...form, tuning: "--TuneBestGraph", extra: original }).error).toMatch(/tuning/);
    }
  });

  it.each(["Avx2", "Avx512", "Jit"])("respects %s hash flag order", (method) => {
    const error = (extra) => createCommand({ ...defaults, keys: "sample.keys", extra }).error;
    const clear = "--DoNotHashAllKeysFirst";
    const enable = "--TryUse" + method + "HashFunction";
    const disable = "--DoNotTryUse" + method + "HashFunction";
    expect(error(clear)).toBe("");
    expect(error(clear + " " + enable.toLowerCase())).toMatch(/HashAllKeysFirst/);
    expect(error(enable + " " + clear)).toBe("");
    expect(error(clear + " " + enable + " " + disable)).toBe("");
    expect(error(clear + " " + disable + " " + enable)).toMatch(/HashAllKeysFirst/);
    expect(error(clear + " " + enable + " --HashAllKeysFirst")).toBe("");
    expect(error(clear + " " + enable + " " + clear)).toBe("");
  });

  it("checks vertex pair options against the final hash mode", () => {
    const error = (extra) => createCommand({ ...defaults, keys: "sample.keys", extra }).error;
    const clear = "--DoNotHashAllKeysFirst";
    const pages = "--TryLargePagesForVertexPairs";
    const enable = "--EnableWriteCombineForVertexPairs";
    const remove = "--RemoveWriteCombineAfterSuccessfulHashKeys";
    for (const flag of [pages, enable, remove]) {
      expect(error(clear + " " + flag.toLowerCase())).toMatch(/HashAllKeysFirst/);
      expect(error(flag + " " + clear)).toMatch(/HashAllKeysFirst/);
      const valid = flag === remove ? enable + " " + flag : flag;
      expect(error(valid + " " + clear + " --HashAllKeysFirst")).toBe("");
    }
    expect(error(pages + " " + enable)).toMatch(/large pages/i);
    expect(error(remove)).toMatch(/EnableWriteCombine/);
    expect(error(pages + " " + remove)).toBe("");
  });

  it("shows the Windows table compiler and who controls compilation", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(platformResponse("win32")));
    renderApp("/user/create");
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Keys path"), "sample.keys");
    await user.click(screen.getByText("Advanced options"));
    const extra = screen.getByLabelText("Extra arguments");
    const preview = screen.getByTestId("command-preview");
    const msbuild = "Compile outputs with MSBuild";
    const llvm = "Compile in memory with LLVM JIT";
    expect(screen.getByLabelText(msbuild)).not.toBeChecked();
    await user.type(extra, "--jit");
    expect(screen.getByLabelText(llvm)).not.toBeChecked();
    expect(preview).not.toHaveTextContent("--Compile");
    await user.click(screen.getByLabelText(llvm));
    expect(preview).toHaveTextContent("--Compile --Jit");
    expect(screen.getByText(/MSBuild will be skipped/)).toBeVisible();
    await user.clear(extra);
    expect(screen.getByLabelText(msbuild)).toBeChecked();
    expect(screen.queryByText(/MSBuild will be skipped/)).toBeNull();

    await user.click(screen.getByRole("button", { name: "Bulk Create" }));
    await user.type(extra, "--compile --jitrawdog --Jit");
    const forced = screen.getByLabelText(/RawDog JIT.*Extra arguments/);
    expect(forced).toBeChecked();
    expect(forced).toBeDisabled();
    expect(preview.textContent.match(/--Compile\b/g)).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Run locally" })).toBeEnabled();
    await user.clear(extra);
    expect(screen.getByLabelText(msbuild)).toBeEnabled();
    await user.click(screen.getByLabelText(msbuild));
    await user.type(extra, "--Compile");
    expect(screen.getByLabelText(/MSBuild.*Extra arguments/)).toBeChecked();
    await user.clear(extra);
    expect(screen.getByLabelText(msbuild)).not.toBeChecked();
  });

  it("allows binary-only compilation only with a native JIT compile option", () => {
    const form = { ...defaults, keys: "sample.keys", artifacts: "--BinaryOnly" };
    const parser = readFileSync("../src/PerfectHash/ExtractArg.c", "utf8");
    const jit = Array.from(parser.matchAll(/\bDECL_ARG\((Jit\w*)\)/g), ([, name]) => name);
    expect(jit).toContain("Jit");
    for (const mode of ["create", "bulk"]) {
      const error = (extra) => createCommand({ ...form, mode, extra }).error;
      expect(error("")).toBe("");
      expect(error("--compile")).toMatch(/BinaryOnly/);
      expect(error("--Compile --TryUseJitHashFunction")).toMatch(/BinaryOnly/);
      expect(error("--JitVectorIndex32x16 --Compile")).toMatch(/BinaryOnly/);
      for (const name of jit) {
        const flag = "--" + name + (name === "JitMaxIsa" ? "=Auto" : "");
        const width = name === "JitIndex64" ? "64" : "32";
        const command = createCommand({ ...form, mode, width, extra: flag + " --Compile" });
        expect(command.error, flag).toBe("");
        expect(command.jitBackend, flag).toBe(name === "JitRawDog" ? "RawDog" : "LLVM");
      }
      expect(error("--Compile --jitmaxisa=Avx2")).toBe("");
      expect(error("--Compile --JitMaxIsa=invalid")).toMatch(/JitMaxIsa/);
      expect(error("--Compile --Jit=false")).toMatch(/takes no value/);
      expect(error("--Compile --Jit --NoFileIo")).toMatch(/NoFileIo/);
    }
    const windows = { ...form, artifacts: "", shell: "powershell", compile: true, extra: "--binaryonly" };
    expect(createCommand(windows).error).toMatch(/BinaryOnly/);
    expect(createCommand({ ...windows, extra: "--BinaryOnly --JitRawDog" }).error).toBe("");
  });

  it.each(["create", "bulk"])("requires the right output for %s compilation", (mode) => {
    const form = { ...defaults, mode, keys: "sample.keys" };
    const error = (extra, change) => createCommand({ ...form, extra, ...change }).error;
    expect(error("--Compile", { shell: "posix" })).toMatch(/POSIX.*Jit/);
    expect(error("--Compile --TryUseJitHashFunction", { shell: "posix" })).toMatch(/POSIX.*Jit/);
    expect(error("--Compile --Jit", { shell: "posix" })).toBe("");
    expect(error("--Compile", { shell: "powershell" })).toBe("");
    expect(error("", { shell: "powershell", compile: true })).toBe("");
    expect(error("--NoFileIo --Compile")).toMatch(/NoFileIo/);
    expect(error("--NoFileIo --Compile --JitRawDog")).toBe("");
    expect(error("--CreateOnly")).toMatch(/SkipTestAfterCreate/);
    const skip = { artifacts: "--BinaryOnly", skipTest: true };
    expect(error("--CreateOnly --Jit", skip)).toBe("");
    expect(error("--CreateOnly --Compile --JitIndex4", skip)).toMatch(/CreateOnly/);
    expect(error("--Compile --Jit", skip)).toBe("");
  });

  it("checks JIT layout and key restrictions only during compilation", () => {
    const form = { ...defaults, keys: "sample.keys" };
    const error = (extra, change) => createCommand({ ...form, extra, ...change }).error;
    const compile = "--Compile --JitIndex64";
    for (const width of ["auto", "8", "16", "32"]) {
      expect(error(compile, { width })).toMatch(/JitIndex64/);
    }
    expect(error(compile, { keys: "sample.txt" })).toBe("");
    expect(error(compile + " --DisableImplicitKeyDownsizing", { keys: "sample.txt" })).toMatch(/JitIndex64/);
    expect(error(compile + " --JitRawDog", { width: "64" })).toMatch(/JitIndex64/);
    for (const backend of ["--Jit", "--JitRawDog"]) {
      expect(error("--DisableImplicitKeyDownsizing --Compile " + backend, { width: "64" })).toMatch(/32-bit/);
    }
    for (const flag of ["--JitIndex2", "--JitIndex32x2", "--JitVectorIndex2", "--JitVectorIndex32x2"]) {
      expect(error("--JitRawDog --Compile " + flag)).toMatch(/JitRawDog/);
    }
    for (const flag of ["--Bipartite", "--UseFastRange", "--FastRangeAsymmetryPreset=L2", "--FastRangeBank1Ratio=1"]) {
      expect(error(flag + " --Compile --JitMaxIsa=Auto")).toMatch(/JitRawDog/);
      expect(error(flag + " --Compile --JitRawDog")).toBe("");
      expect(error(flag + " --JitIndex64")).toBe("");
    }
  });

  it("checks native 64-bit output and hash restrictions only for confirmed full-width input", () => {
    const form = { ...defaults, keys: "K64.keys", width: "infer", extra: "--DisableImplicitKeyDownsizing" };
    expect(createCommand(form).error).toBe("");
    for (const change of [{ artifacts: "--BinaryOnly" }, { hash: "XorShiftMultiplyRX" }, { jit: true }]) {
      expect(createCommand({ ...form, ...change }).error).toMatch(/64-bit/);
    }
    const error = (flags) => createCommand({ ...form, extra: form.extra + " " + flags }).error;
    for (const flags of ["--GraphImpl=1", "--GraphImpl=2", "--TryUseJitHashFunction",
                         "--UseOriginalSeededHashRoutines", "--HashAllKeysFirst --DoNotHashAllKeysFirst"]) {
      expect(error(flags)).toMatch(/64-bit/);
    }
    expect(error("--GraphImpl=3 --DoNotHashAllKeysFirst --HashAllKeysFirst")).toBe("");
    for (const change of [{ keys: "sample.txt" }, { mode: "bulk" }, { extra: "" }]) {
      expect(createCommand({ ...form, artifacts: "--BinaryOnly", ...change }).error).toBe("");
    }
  });

  it("treats both file spellings as one Create-only probe subset", () => {
    const form = { ...defaults, keys: "K32.keys", maxSolveAttempts: "" };
    const search = "--FindBestGraph --BestCoverageType=LowestNumberOfCacheLinesUsedByKeysSubset --FixedAttempts=8 ";
    const endpoint = { ...form, objective: "HighestEndpointReadConcentration" };
    for (const extra of ["--KeysSubset=@probes.keys", "--KeysSubsetFile=probes.csv"]) {
      const command = createCommand({ ...form, extra: search + extra });
      expect(command.error).toBe("");
      expect(command.args).toContain(extra);
      expect(createCommand({ ...endpoint, extra, mode: "bulk" }).error).not.toBe("");
      expect(createCommand({ ...endpoint, extra, keysSubset: "1,2" }).error).not.toBe("");
      expect(createCommand({ ...endpoint, width: "64", extra: extra + " --DisableImplicitKeyDownsizing" }).error)
        .toMatch(/32-bit/);
    }
    for (const keysSubset of ["@hot, cold.keys", " @hot, cold.keys"]) {
      expect(createCommand({ ...endpoint, keysSubset }).args).toContain("--KeysSubset=@hot, cold.keys");
    }
    for (const extra of ["--KeysSubset=@", "--KeysSubsetFile=", "--KeysSubset=@a.keys --KeysSubsetFile=b.csv"]) {
      expect(createCommand({ ...endpoint, extra }).error).not.toBe("");
    }
  });

  it("requires host vertex pairs when tuning or ranking endpoints with older GraphImpls", () => {
    const form = { ...defaults, keys: "sample.keys", objective: "LowestWindowedEndpointPages" };
    for (const impl of [1, 2]) {
      const extra = `--GraphImpl=${impl} --DoNotHashAllKeysFirst`;
      expect(createCommand({ ...form, extra }).error).toMatch(/HashAllKeysFirst/);
      expect(createCommand({ ...form, extra, objective: "", tuning: "--TuneBestGraph" }).error)
        .toMatch(/HashAllKeysFirst/);
      expect(createCommand({ ...form, extra, objective: "HighestScore" }).error).toBe("");
      expect(createCommand({ ...form, extra: extra + " --HashAllKeysFirst" }).error).toBe("");
    }
  });

  it("checks key delta screening against the effective search", () => {
    const form = { ...defaults, keys: "sample.keys", hash: "MultiplyShiftRX", extra: "--UseKeyDeltaPreFilter" };
    expect(createCommand({ ...form, tuning: "--TuneBestGraph" }).error).toBe("");
    for (const change of [{ objective: "" }, { width: "64" }, { hash: "XorShiftMultiplyRX" },
                          { objective: "HighestScore" }, { algorithm: "Chm02" }]) {
      expect(createCommand({ ...form, objective: "LowestWindowedEndpointPages", ...change }).error)
        .toMatch(/Key delta/);
    }
  });

  it("validates attempt ranges and the first-winner limit against solution targets", () => {
    const form = { ...defaults, keys: "sample.keys", maxSolveAttempts: "" };
    for (const extra of ["--MinAttempts=0", "--MaxAttempts=-1", "--MinAttempts=10 --MaxAttempts=5"]) {
      expect(createCommand({ ...form, extra }).error).toMatch(/Attempts/);
    }
    expect(createCommand({ ...form, extra: "--MinAttempts=5 --MaxAttempts=5" }).error).toBe("");
    expect(createCommand({ ...defaults, keys: "sample.keys", extra: "--TargetNumberOfSolutions=2" }).error)
      .toMatch(/Max solve attempts/);
  });

  it("validates table dimensions after merging the selected and extra layout options", () => {
    const form = { ...defaults, keys: "sample.keys" };
    for (const extra of ["--FastRange", "--UseFastRange"]) {
      expect(createCommand({ ...form, tableElements: "65152", extra }).error).toBe("");
      expect(createCommand({ ...form, extra: extra + " --TableElements=96" }).error).toMatch(/64/);
    }
    const fast = { ...form, graph: "--UseFastRange", extra: "--TableElements=96" };
    expect(createCommand(fast).error).toMatch(/64/);
    expect(createCommand({ ...fast, extra: fast.extra + " --DoNotTryUseHash16Impl" }).error).toBe("");
    expect(createCommand({ ...form, extra: "--TableElements=96" }).error).toMatch(/power of two/);
  });

  it("checks graph implementation and skew against the effective layout", () => {
    const form = { ...defaults, keys: "sample.keys" };
    for (const graph of ["--UseBipartiteGraph", "--UseFastRange"]) {
      expect(createCommand({ ...form, graph, extra: "--GraphImpl=1" }).error).toMatch(/GraphImpl=3/);
      expect(createCommand({ ...form, graph, extra: "--GraphImpl=3" }).error).toBe("");
    }
    for (const layout of ["--Bipartite", "--FastRange", "--FastRangeAsymmetryPreset=Auto", "--FastRangeBank2Ratio=2"]) {
      expect(createCommand({ ...form, extra: layout + " --GraphImpl=2" }).error).toMatch(/GraphImpl=3/);
    }
    expect(createCommand({ ...form, extra: "--FastRangeAsymmetryPreset=None --GraphImpl=2" }).error).toBe("");
    expect(createCommand({ ...form, extra: "--UseCacheSkew" }).error).toMatch(/FastRange/);
    expect(createCommand({ ...form, extra: "--FastRangeBank1Elements=256 --UseCacheSkew" }).error).toBe("");
  });

  it("validates FastRange bank sizes and conflicts across controls and extra arguments", () => {
    const form = { ...defaults, keys: "sample.keys", graph: "--UseFastRange", bank1Size: ".44" };
    expect(createCommand(form).error).toBe("");
    expect(createCommand({ ...form, asymmetryPreset: "None" }).error).toBe("");
    expect(createCommand({ ...form, asymmetryPreset: "Auto" }).error).toMatch(/either/);
    expect(createCommand({ ...form, tableElements: "65536" }).error).toMatch(/Table elements/);
    expect(createCommand({ ...form, extra: "--FastRangeBank1Elements=512" }).error).toMatch(/either/);
    expect(createCommand({ ...form, cacheSkew: "--UseCacheSkew", extra: "--DisableCacheSkew" }).error)
      .toMatch(/only one/);
    for (const size of ["0", "-1", "4294967296", "NaN", "1e999", "Infinity", "1.2x"]) {
      expect(createCommand({ ...form, bank1Size: size }).error).toMatch(/ratio/);
      expect(createCommand({ ...form, bank2Size: size, bank2Unit: "Elements" }).error).toMatch(/whole/);
    }
    expect(createCommand({ ...form, bank1Unit: "Elements" }).error).toMatch(/whole/);
    expect(createCommand({ ...form, bank1Size: "1e-309" }).error).toMatch(/ratio/);
    expect(createCommand({ ...form, bank1Size: "9e-0001" }).args).toContain("--FastRangeBank1Ratio=9e-1");
    expect(createCommand({ ...form, bank1Size: ".9e0000" }).args).toContain("--FastRangeBank1Ratio=9e-1");
    const extra = "--FastRangeBank2Ratio=0000000000000000000.9";
    expect(createCommand({ ...form, extra }).args).toContain("--FastRangeBank2Ratio=9e-1");
  });

  it("keeps FastRange bank and skew choices separate from fixed sizing", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(platformResponse("linux")));
    renderApp("/user/create");
    const user = userEvent.setup();
    const preview = screen.getByTestId("command-preview");
    const run = screen.getByRole("button", { name: "Run locally" });
    await user.type(screen.getByLabelText("Keys path"), "sample.keys");
    const graph = screen.getByLabelText("Graph layout");
    await user.selectOptions(graph, "--UseFastRange");
    const preset = screen.getByLabelText("Asymmetry preset");
    for (const name of ["None", "L1", "L2", "L3", "Auto"]) {
      await user.selectOptions(preset, name);
      expect(preview).toHaveTextContent("--FastRangeAsymmetryPreset=" + name);
      expect(run).toBeEnabled();
    }
    await user.type(screen.getByLabelText("Table elements"), "65536");
    expect(run).toBeDisabled();
    await user.selectOptions(preset, "");
    expect(run).toBeEnabled();
    for (const flag of ["--UseCacheSkew", "--DisableCacheSkew"]) {
      await user.selectOptions(screen.getByLabelText("Cache skew"), flag);
      expect(preview).toHaveTextContent(flag);
      expect(run).toBeDisabled();
    }
    await user.clear(screen.getByLabelText("Table elements"));
    await user.click(screen.getByText("Advanced options"));
    await user.type(screen.getByLabelText("Bank 1 size"), "0.44");
    await user.selectOptions(screen.getByLabelText("Bank 2 unit"), "Elements");
    await user.type(screen.getByLabelText("Bank 2 size"), "100000");
    expect(preview).toHaveTextContent("--FastRangeBank1Ratio=0.44 --FastRangeBank2Elements=100000");
    expect(run).toBeEnabled();
    await user.selectOptions(graph, "--UseBipartiteGraph");
    expect(preview).not.toHaveTextContent(/CacheSkew|FastRange/);
    expect(run).toBeEnabled();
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
