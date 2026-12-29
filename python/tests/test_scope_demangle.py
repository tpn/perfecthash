# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Verify MSVC, CHPEv2 ARM64EC and Itanium C++ demangling across Scope."""

from __future__ import annotations

import dataclasses
import json
import pickle
from pathlib import Path

import pytest
from typer.testing import CliRunner

from perfecthash.cli import app
from perfecthash.scope import report, symbols
from perfecthash.scope.demangle import demangle_symbol, describe_symbol
from perfecthash.scope.export import export
from perfecthash.ui import (
    CaptureConfigRequest,
    DurationSpikeStat,
    LiveCaptureStatus,
    ModuleSummary,
    ProcessSummary,
)
from perfecthash.ui.phscope_io import (
    FunctionRecord,
    ModuleRecord,
    ScopeArtifact,
    diff_phscope,
)
from perfecthash.ui.server import ScopeLiveServer
from perfecthash.ui.tui import ScopeTuiRunner, render_tui_frame
from test_ui_server import _bulk, _export, _get
from test_ui_tui import _Screen

runner = CliRunner()


@pytest.mark.parametrize(
    ("raw", "qualified", "signature"),
    [
        # MSVC x64 methods, backrefs, ctors/dtors, operators, pointers & lambdas
        (
            "?executeFrameDrawList@RendererD3D11@bp@@QEAAXPEAVFrameDrawList@2@@Z",
            "bp::RendererD3D11::executeFrameDrawList",
            "bp::RendererD3D11::executeFrameDrawList(bp::FrameDrawList*)",
        ),
        (
            "?RenderScene@OTWDriverClass@@QEAAXPEAVFrameDrawList@bp@@"
            "PEAVCameraDrawList@3@V?$vector3t@N@@V?$vector3t@M@@AEBUTrotation@@"
            "PEAVTextureHandle@@55_N66W4DoToneMapping@HDRLightingEffect@@"
            "MW4VrEye@@AEBW4ExternalRenderingMode@@W4DoShadowMap@1@@Z",
            "OTWDriverClass::RenderScene",
            "OTWDriverClass::RenderScene(bp::FrameDrawList*, bp::CameraDrawList*, "
            "vector3t<double>, vector3t<float>, Trotation const&, TextureHandle*, "
            "TextureHandle*, TextureHandle*, bool, bool, bool, "
            "HDRLightingEffect::DoToneMapping, float, VrEye, "
            "ExternalRenderingMode const&, OTWDriverClass::DoShadowMap)",
        ),
        (
            "??1ALock@@QEAA@XZ",
            "ALock::~ALock",
            "ALock::~ALock()",
        ),
        (
            "??0?$Heap@_KPEAUInternalPacket@RakNet@@$0A@@DataStructures@@QEAA@XZ",
            "DataStructures::Heap<unsigned __int64, RakNet::InternalPacket*, 0>::Heap",
            (
                "DataStructures::Heap<unsigned __int64, RakNet::InternalPacket*, 0>"
                "::Heap()"
            ),
        ),
        (
            "?GetSoundId@InputFunctionHashTable@@QEBAHP6AXKHPEAX@Z@Z",
            "InputFunctionHashTable::GetSoundId",
            (
                "InputFunctionHashTable::GetSoundId("
                "void (*)(unsigned long, int, void*)) const"
            ),
        ),
        (
            "??BFoo@@QEBAHXZ",
            "Foo::operator int",
            "Foo::operator int() const",
        ),
        (
            "??_ERenderOTW@@UEAAPEAXI@Z",
            "RenderOTW::`vector deleting destructor'",
            "RenderOTW::`vector deleting destructor'(unsigned int)",
        ),
        (
            "?log@@YAXPEBDZZ",
            "log",
            "log(char const*, ...)",
        ),
        (
            "?take_arr@@YAXAEAY0BA@$$CBD@Z",
            "take_arr",
            "take_arr(char const (&)[16])",
        ),
        (
            "?mptr@@YAXP8Foo@@EAAXH@ZPEQ1@H@Z",
            "mptr",
            "mptr(void (Foo::*)(int), int Foo::*)",
        ),
        (
            "?refqual@Foo@@QEGAAXXZ",
            "Foo::refqual",
            "Foo::refqual() &",
        ),
        (
            "?rrefqual@Foo@@QEHAAXXZ",
            "Foo::rrefqual",
            "Foo::rrefqual() &&",
        ),
        (
            "??$parse_format_string@$0A@DUformat_handler@?1???$vformat_to@D@detail@v10@fmt@@"
            "YAXAEAV?$buffer@D@234@V?$basic_string_view@D@34@V?$basic_format_args@"
            "V?$basic_format_context@Vappender@v10@fmt@@D@v10@fmt@@@34@Vlocale_ref@234@@Z@@"
            "detail@v10@fmt@@YAXV?$basic_string_view@D@12@$$QEAUformat_handler@"
            "?1???$vformat_to@D@012@YAXAEAV?$buffer@D@012@0V?$basic_format_args@"
            "V?$basic_format_context@Vappender@v10@fmt@@D@v10@fmt@@@12@Vlocale_ref@012@@Z@@Z",
            "fmt::v10::detail::parse_format_string<0, char, "
            "`fmt::v10::detail::vformat_to<char>'::`2'::format_handler>",
            "fmt::v10::detail::parse_format_string<0, char, "
            "`fmt::v10::detail::vformat_to<char>'::`2'::format_handler>("
            "fmt::v10::basic_string_view<char>, "
            "`fmt::v10::detail::vformat_to<char>'::`2'::format_handler&&)",
        ),
        (
            "?_Do_call@?$_Func_impl_no_alloc@V<lambda_1>@?1??RenderWithShaders@"
            "?$DynamicPolyBuffer@VVertexPosition@@@@QEAAXPEAVIRenderer@bp@@@Z@X$$V@std@@EEAAXXZ",
            "std::_Func_impl_no_alloc<`DynamicPolyBuffer<VertexPosition>::RenderWithShaders'"
            "::`2'::<lambda_1>, void>::_Do_call",
            "std::_Func_impl_no_alloc<`DynamicPolyBuffer<VertexPosition>::RenderWithShaders'"
            "::`2'::<lambda_1>, void>::_Do_call()",
        ),
        # CHPEv2 ARM64EC $$h and #-prefixed symbols
        (
            "?GetMaterialManager@RendererD3D11@bp@@$$hUEAAPEAVIMaterialManager@2@XZ",
            "bp::RendererD3D11::GetMaterialManager",
            "bp::RendererD3D11::GetMaterialManager()",
        ),
        (
            "?GetLODBasePoint@Render3D@@$$hQEAA?AV?$vector3t@N@@XZ",
            "Render3D::GetLODBasePoint",
            "Render3D::GetLODBasePoint()",
        ),
        (
            "#?Render2DTri@Render2D@@$$hUEAAXMMMMMM@Z",
            "Render2D::Render2DTri",
            "Render2D::Render2DTri(float, float, float, float, float, float)",
        ),
        (
            "#memcpy_unaligned",
            "memcpy_unaligned",
            "memcpy_unaligned",
        ),
        (
            "??$?0H@Foo@@QEAA@H@Z",
            "Foo::Foo<int>",
            "Foo::Foo<int>(int)",
        ),
        (
            "?foo$$helper@@YAXXZ",
            "foo$$helper",
            "foo$$helper()",
        ),
        (
            "??$foo@$1?x@@3HA@@YAXXZ",
            "foo<&x>",
            "foo<&x>()",
        ),
        (
            "?f@@YAXPEAP6AXH@Z@Z",
            "f",
            "f(void (**)(int))",
        ),
        (
            "?_Execute_once@std@@YAHAEAUonce_flag@1@P6AHPEAX1PEAPEAX@Z1@Z",
            "std::_Execute_once",
            "std::_Execute_once(std::once_flag&, int (*)(void*, void*, void**), void*)",
        ),
        (
            "?h2@@YAXP6AXPAX@Z0@Z",
            "h2",
            "h2(void (*)(void*), void*)",
        ),
        (
            "?f@@YAXAEBQEAH@Z",
            "f",
            "f(int* const&)",
        ),
        (
            "?f@@YAXP6AHH@_E@Z",
            "f",
            "f(int (*)(int) noexcept)",
        ),
        (
            "??$templ@$$BY02H@@YAXAEAY02H@Z",
            "templ<int[3]>",
            "templ<int[3]>(int (&)[3])",
        ),
        # Itanium C++ ABI (_Z / __Z) + ELF @plt, version tags and compiler clones
        (
            "_ZN2bp13RendererD3D1120executeFrameDrawListEPNS_13FrameDrawListE",
            "bp::RendererD3D11::executeFrameDrawList",
            "bp::RendererD3D11::executeFrameDrawList(bp::FrameDrawList*)",
        ),
        (
            "_Z1fIiEv3BoxIdET_",
            "f<int>",
            "f<int>(Box<double>, int)",
        ),
        (
            "_Z3fooIcEvSt6vectorIiSaIiEET_",
            "foo<char>",
            "foo<char>(std::vector<int, std::allocator<int>>, char)",
        ),
        (
            "_Z5caf\u00e9v",
            "caf\u00e9",
            "caf\u00e9()",
        ),
        (
            "_Z1fIJidEEvDpT_",
            "f<int, double>",
            "f<int, double>(int, double)",
        ),
        (
            "_Z1fIJEEvDpT_",
            "f<>",
            "f<>()",
        ),
        (
            "_Z1fIRiEvOT_",
            "f<int&>",
            "f<int&>(int&)",
        ),
        (
            "_Z1fRA3_i",
            "f",
            "f(int (&)[3])",
        ),
        (
            "_Z1fA2_A3_i",
            "f",
            "f(int[2][3])",
        ),
        (
            "_Z1gIL_ZN3foo3barEEEiv",
            "g<foo::bar>",
            "g<foo::bar>()",
        ),
        (
            "_Z1fIJidEEvDp3BoxIT_E",
            "f<int, double>",
            "f<int, double>(Box<int>, Box<double>)",
        ),
        (
            "_ZNSaIcEC1Ev",
            "std::allocator<char>::allocator",
            "std::allocator<char>::allocator()",
        ),
        (
            "_Z1fRA3_iS0_",
            "f",
            "f(int (&)[3], int (&)[3])",
        ),
        (
            "_Z1fRFviE",
            "f",
            "f(void (&)(int))",
        ),
        (
            "_Z1fM1AKFviE",
            "f",
            "f(void (A::*)(int) const)",
        ),
        (
            "_ZL3foov",
            "foo",
            "foo()",
        ),
        (
            "_ZNK1AcvT_IiEEv",
            "A::operator int<int>",
            "A::operator int<int>() const",
        ),
        (
            "_Z1fDd",
            "f",
            "f(decimal64)",
        ),
        (
            "_Z1fd",
            "f",
            "f(double)",
        ),
        (
            "_ZTch0_v0_n24_N1A1fEv",
            "covariant return thunk to A::f",
            "covariant return thunk to A::f()",
        ),
        (
            "_Z1fIJidEEvDpT_S1_",
            "f<int, double>",
            "f<int, double>(int, double, int, double)",
        ),
        (
            "_ZNK1AcvPT_IiEEv",
            "A::operator int*<int>",
            "A::operator int*<int>() const",
        ),
        (
            "_Z1fPPFviE",
            "f",
            "f(void (**)(int))",
        ),
        (
            "_Z1fRPA3_i",
            "f",
            "f(int (*&)[3])",
        ),
        (
            "_ZN1DCI11BEi",
            "D::B",
            "D::B(int)",
        ),
        (
            "_Z1fRK3BoxIPFviEE",
            "f",
            "f(Box<void (*)(int)> const&)",
        ),
        (
            "_Z1fIRA3_KcEvOT_",
            "f<char const (&)[3]>",
            "f<char const (&)[3]>(char const (&)[3])",
        ),
        (
            "_Z1fIJidEEvDpT_DpPS0_",
            "f<int, double>",
            "f<int, double>(int, double, int*, double*)",
        ),
        (
            "_Z1fM1AKFviES1_",
            "f",
            "f(void (A::*)(int) const, void (A::*)(int) const)",
        ),
        (
            "__ZNK11DrawableBSP18RandomGeometryDrawER9RenderOTW",
            "DrawableBSP::RandomGeometryDraw",
            "DrawableBSP::RandomGeometryDraw(RenderOTW&) const",
        ),
        (
            "_ZN5ALockD1Ev@plt",
            "ALock::~ALock@plt",
            "ALock::~ALock()@plt",
        ),
        (
            "_ZNSirsEPFRSiS_E@@GLIBCXX_3.4",
            "std::istream::operator>>@@GLIBCXX_3.4",
            "std::istream::operator>>(std::istream& (*)(std::istream&))@@GLIBCXX_3.4",
        ),
        (
            "_ZN3app6Engine4tickEi.cold.0",
            "app::Engine::tick [clone .cold.0]",
            "app::Engine::tick(int) [clone .cold.0]",
        ),
        # Plain C and already-undecorated PDB symbols pass through untouched
        (
            "zip_source_read",
            "zip_source_read",
            "zip_source_read",
        ),
        (
            "ImGui::RenderWindowDecorations",
            "ImGui::RenderWindowDecorations",
            "ImGui::RenderWindowDecorations",
        ),
    ],
)
def test_demangle_modes(raw: str, qualified: str, signature: str) -> None:
    info = describe_symbol(raw)
    assert info.raw == raw
    assert info.qualified == qualified
    assert info.signature == signature
    assert demangle_symbol(raw) == qualified
    assert demangle_symbol(raw, "qualified") == qualified
    assert demangle_symbol(raw, "signature") == signature
    assert demangle_symbol(raw, "raw") == raw


@pytest.mark.parametrize(
    "malformed",
    [
        "",
        "?",
        "??",
        "??_C",
        "??_Cgarbage",
        "#123",
        "#bad space",
        "?unterminated",
        "?foo@@YAXX",
        "?x@@3Hgarbage",
        "?foo@bar@@QEAAXXZ_trailing_garbage",
        "_Z",
        "_Z0",
        "_ZNEv",
        "_Z1fIiEvT0_",
        "_ZN3foo",
        "_ZNIiE1fEv",
        "_ZN3fooUlvE\u00b2_E",
        "_ZZ3foovE1x_\u00b2",
        "_ZN999truncated",
        "_ZN" + "1a" * 5000 + "E",
        "?" + "?$Wrap@" * 80 + "H" + "@" * 80 + "@YAXXZ",
        "?x@" + "?1??1??a@" * 40,
        "_ZN1Acv" + "N1Bcv" * 28 + "i" + "IiEE" * 28 + "IiEEv",
        "_Z1f" + "N1Acv1AIL_Z1f" * 14 + "i" + "EEIiEE" * 14,
    ],
)
def test_malformed_and_deep_inputs_fall_back_to_raw(malformed: str) -> None:
    info = describe_symbol(malformed)
    assert info.raw == info.qualified == info.signature == malformed


def test_unbalanced_angle_brackets_in_identifier_do_not_crash() -> None:
    info = describe_symbol("??0>bad<T>@@QEAA@XZ")
    assert info.qualified == ">bad<T>::>bad<T>"


def test_invalid_symbol_mode_rejected() -> None:
    with pytest.raises(ValueError, match="unknown symbol display mode"):
        demangle_symbol("?Cycle@OTWDriverClass@@QEAAXXZ", "pretty")  # type: ignore[arg-type]


def test_symbol_filter_matches_demangled_and_preserves_raw_records() -> None:
    module = symbols._Module(
        ModuleSummary(0, "Falcon BMS.exe", r"C:\Falcon BMS.exe", 0x140000000, 0x10000),
        2,
        (
            (
                0x1000,
                64,
                "?GetMaterialManager@RendererD3D11@bp@@$$hUEAAPEAVIMaterialManager@2@XZ",
            ),
            (
                0x1100,
                128,
                "?executeFrameDrawList@RendererD3D11@bp@@$$hUEAAXPEAVFrameDrawList@2@@Z",
            ),
            (0x1200, 32, "??1ALock@@$$hQEAA@XZ"),
            (0x1300, 48, "zip_source_read"),
        ),
    )

    by_ns = symbols._assemble([module], symbol_filter="*bp::RendererD3D11::*")
    assert [f.symbol for f in by_ns.functions] == [
        "?GetMaterialManager@RendererD3D11@bp@@$$hUEAAPEAVIMaterialManager@2@XZ",
        "?executeFrameDrawList@RendererD3D11@bp@@$$hUEAAXPEAVFrameDrawList@2@@Z",
    ]

    by_dtor = symbols._assemble([module], symbol_filter="*~ALock*")
    assert [f.symbol for f in by_dtor.functions] == ["??1ALock@@$$hQEAA@XZ"]

    # Signature-only match: neither raw nor qualified has '(bp::FrameDrawList*)'.
    by_sig = symbols._assemble([module], symbol_filter="*(bp::FrameDrawList*)*")
    assert len(by_sig.functions) == 1
    assert by_sig.functions[0].entry_va == 0x140001100


def test_reports_tui_server_and_exports_preserve_raw_linker_names(
    tmp_path: Path,
) -> None:
    raw_ec = "?GetMaterialManager@RendererD3D11@bp@@$$hUEAAPEAVIMaterialManager@2@XZ"
    raw_x64 = "?executeFrameDrawList@RendererD3D11@bp@@QEAAXPEAVFrameDrawList@2@@Z"
    raw_elf = "_ZN5ALockD1Ev"

    trace = ScopeArtifact(
        [ModuleRecord(0x140000000, 0x10000, "Falcon BMS.exe")],
        [
            FunctionRecord(0x140001000, 32, 0, raw_ec, cluster_id=0),
            FunctionRecord(0x140002000, 96, 0, raw_x64, cluster_id=1),
            FunctionRecord(0x140003000, 24, 0, raw_elf, cluster_id=2),
        ],
    )
    trace.append_epoch({0: 10, 1: 5, 2: 2})
    trace.append_epoch({0: 4000, 1: 900, 2: 50}, phase_id=1)

    path = tmp_path / "falcon.phscope"
    trace.write(path)

    # Saved .phscope files and linker exports retain exact raw decorated names.
    with ScopeArtifact.open(path) as replay:
        assert [f.symbol for f in replay.functions] == [raw_ec, raw_x64, raw_elf]
        assert export(replay, "msvc").decode().splitlines() == [
            raw_ec,
            raw_x64,
            raw_elf,
        ]
        md_qual = report.summary(replay, top=3)
        assert "bp::RendererD3D11::GetMaterialManager" in md_qual
        assert "$$h" not in md_qual
        md_sig = report.summary(replay, top=3, symbols="signature")
        assert "bp::RendererD3D11::executeFrameDrawList(bp::FrameDrawList*)" in md_sig
        md_raw = report.summary(replay, top=3, symbols="raw")
        assert raw_ec in md_raw and raw_x64 in md_raw

    tmpl_trace = ScopeArtifact(
        [ModuleRecord(0x140000000, 0x1000, "my_app.exe")],
        [
            FunctionRecord(0x140000100, 16, 0, "_Z1fIiEvT_"),
            FunctionRecord(0x140000200, 16, 0, "_ZN1AixEi"),
            FunctionRecord(
                0x140000300,
                16,
                0,
                "?run@<lambda_1>@?1??outer@@YAXXZ@QEBAXXZ",
            ),
            FunctionRecord(0x140000400, 16, 0, "zip_source_read"),
            FunctionRecord(0x140000500, 16, 0, "_Z1fPFviES0_"),
        ],
    )
    tmpl_trace.append_epoch({0: 100, 1: 80, 2: 60, 3: 40, 4: 20})
    md_code_cells = report.summary(tmpl_trace, top=5, symbols="signature")
    assert "| my_app.exe | `f<int>(int)` |" in md_code_cells
    assert "| my_app.exe | `A::operator[](int)` |" in md_code_cells
    assert (
        "| my_app.exe | `` `outer'::`2'::<lambda_1>::run() const `` |" in md_code_cells
    )
    assert "| my_app.exe | zip_source_read |" in md_code_cells
    assert "| my_app.exe | `f(void (*)(int), void (*)(int))` |" in md_code_cells

    # JSON keeps `symbol` raw for overload identity and adds display fields.
    cli_qual = runner.invoke(
        app, ["scope", "summary", str(path), "--format", "json", "--top", "2"]
    )
    assert cli_qual.exit_code == 0, cli_qual.output
    qual_spikes = json.loads(cli_qual.stdout)["spikes"]
    assert [s["symbol"] for s in qual_spikes] == [raw_ec, raw_x64]
    assert [s["qualified_symbol"] for s in qual_spikes] == [
        "bp::RendererD3D11::GetMaterialManager",
        "bp::RendererD3D11::executeFrameDrawList",
    ]
    assert [s["display_symbol"] for s in qual_spikes] == [
        "bp::RendererD3D11::GetMaterialManager",
        "bp::RendererD3D11::executeFrameDrawList",
    ]
    cli_raw = runner.invoke(
        app,
        [
            "scope",
            "summary",
            str(path),
            "--format",
            "json",
            "--top",
            "2",
            "--symbols",
            "raw",
        ],
    )
    assert cli_raw.exit_code == 0, cli_raw.output
    assert [s["display_symbol"] for s in json.loads(cli_raw.stdout)["spikes"]] == [
        raw_ec,
        raw_x64,
    ]

    # Terminal TUI default + [n] cycle
    assert "bp::RendererD3D11::GetMaterialManager" in render_tui_frame(trace)
    assert "GetMaterialManager()" in render_tui_frame(trace, symbols="signature")
    assert "$$h" in render_tui_frame(trace, symbols="raw")
    screen = _Screen()
    tui = ScopeTuiRunner(trace, output=screen, width=140, height=24)
    tui.start()
    try:
        assert "bp::RendererD3D11::GetMaterialManager" in screen.patch()
        tui.send_key("n")
        sig_patch = screen.patch()
        assert "Leading symbol (signature)" in sig_patch
        assert "GetMaterialManager()" in sig_patch
        tui.send_key("n")
        raw_patch = screen.patch()
        assert "Leading symbol (raw)" in raw_patch
        assert "$$h" in raw_patch
        tui.send_key("q")
        tui.join(timeout=5)
    finally:
        tui.stop()

    # Diff and HTTP server endpoints
    diff_rep = diff_phscope(trace, trace, rows=3, grouping="hot")
    assert dataclasses.asdict(diff_rep)["matched_functions"] == 3
    assert pickle.loads(pickle.dumps(diff_rep)).row_labels == (
        raw_ec,
        raw_x64,
        raw_elf,
    )
    assert diff_rep.row_labels == (raw_ec, raw_x64, raw_elf)
    assert diff_rep.row_labels_by_mode["qualified"] == (
        "bp::RendererD3D11::GetMaterialManager",
        "bp::RendererD3D11::executeFrameDrawList",
        "ALock::~ALock",
    )

    class _DurationCtrl:
        def capabilities(self) -> dict[str, object]:
            return {"platform": "linux", "backends": ["perf"], "supports_pdb": False}

        def list_processes(self, query: str = "") -> list[ProcessSummary]:
            return []

        def list_modules(self, pid: int) -> list[ModuleSummary]:
            return []

        def associate_pdb(
            self, pid: int, module_path: str, pdb_path: str, *, force: bool = False
        ) -> ModuleSummary:
            raise NotImplementedError

        def start_capture(
            self, request: CaptureConfigRequest, server: ScopeLiveServer
        ) -> LiveCaptureStatus:
            raise NotImplementedError

        def update_live_config(
            self, *, counter_mode: str | None = None, granularity: str | None = None
        ) -> LiveCaptureStatus:
            raise NotImplementedError

        def stop_capture(self) -> LiveCaptureStatus:
            return LiveCaptureStatus(False)

        def capture_status(self) -> LiveCaptureStatus:
            return LiveCaptureStatus(False)

        def top_durations(self, limit: int = 25) -> list[DurationSpikeStat]:
            return [
                DurationSpikeStat(
                    1,
                    raw_x64,
                    "Falcon BMS.exe",
                    0x140002000,
                    10,
                    30_000_000,
                    3_000_000,
                    28_000_000,
                )
            ]

    with ScopeLiveServer(
        trace, mode="replay", rows=3, controller=_DurationCtrl()
    ) as server:
        meta, _ = _bulk(_get(server, "/api/waterfall?rows=3&grouping=hot"))
        assert meta["row_labels"] == [raw_ec, raw_x64, raw_elf]
        assert meta["row_labels_by_mode"]["qualified"] == [
            "bp::RendererD3D11::GetMaterialManager",
            "bp::RendererD3D11::executeFrameDrawList",
            "ALock::~ALock",
        ]
        assert meta["row_labels_by_mode"]["signature"][1] == (
            "bp::RendererD3D11::executeFrameDrawList(bp::FrameDrawList*)"
        )
        spikes = json.loads(_get(server, "/api/epoch/1/spikes?top=3"))
        top = spikes["spikes"][0]
        assert top["symbol"] == raw_ec
        assert top["qualified_symbol"] == "bp::RendererD3D11::GetMaterialManager"
        assert top["signature_symbol"] == "bp::RendererD3D11::GetMaterialManager()"
        dur = spikes["top_durations"][0]
        assert dur["symbol"] == raw_x64
        assert dur["qualified_symbol"] == "bp::RendererD3D11::executeFrameDrawList"
        assert (
            dur["signature_symbol"]
            == "bp::RendererD3D11::executeFrameDrawList(bp::FrameDrawList*)"
        )
        assert _export(server, "msvc").decode().splitlines() == [
            raw_ec,
            raw_x64,
            raw_elf,
        ]
