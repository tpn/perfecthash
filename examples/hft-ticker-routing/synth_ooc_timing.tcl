# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Run in a separate output directory for each profile.
# vivado -mode batch -source synth_ooc_timing.tcl -tclargs reload
set dir [file dirname [file normalize [info script]]]
set profile reload
if {$argc} { set profile [lindex $argv 0] }
set part xcku5p-ffvb676-2-e
puts "Vivado [version -short], profile $profile, device $part"
if {[llength [get_parts -quiet $part]] != 1} {
    error "Requested device $part is unavailable"
}

set options {}
switch -exact -- $profile {
    reload {
        set top reload_router
        set sources {reload_mul reload_lane reload_memory reload_router}
    }
    pilot8 - pilot16 {
        set top pilot_router
        set sources {pilot_delay pilot_mul pilot_mul64 pilot_memory pilot_router}
        set options [list -generic TAG_BITS=[string range $profile 5 end]]
    }
    default { error "Expected reload, pilot8 or pilot16" }
}
foreach name $sources {
    read_verilog -sv [file join $dir $name.sv]
}
read_xdc [file join $dir constraints_322mhz.xdc]
synth_design -mode out_of_context -top $top -part $part {*}$options
write_checkpoint -force synth.dcp
report_utilization -hierarchical -file synth_utilization.rpt
opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force routed.dcp
report_route_status -file route_status.rpt
report_drc -file drc.rpt
report_utilization -hierarchical -file utilization.rpt
check_timing -verbose -file check_timing.rpt
report_clock_utilization -file clocks.rpt
report_timing_summary -delay_type min_max -report_unconstrained -file timing.rpt
foreach kind {max min} {
    report_timing -delay_type $kind -max_paths 20 -file paths_$kind.rpt
    set worst [get_timing_paths -delay_type $kind -max_paths 1]
    if {![llength $worst]} { error "Missing $kind timing paths" }
    set slack($kind) [get_property SLACK $worst]
}
set fp [open primitives.txt w]
foreach cell [get_cells -hier -filter {REF_NAME =~ RAMB* || REF_NAME =~ DSP48*}] {
    puts $fp "$cell [get_property REF_NAME $cell]"
    foreach prop {AREG BREG MREG PREG DOA_REG DOB_REG RAM_MODE} {
        if {[lsearch -exact [list_property $cell] $prop] >= 0} {
            puts $fp "  $prop [get_property $prop $cell]"
        }
    }
}
close $fp
puts "Post-route setup WNS $slack(max) ns, hold WHS $slack(min) ns"
if {$slack(max) < 0 || $slack(min) < 0} {
    error "Timing failed. See timing.rpt and paths_*.rpt"
}
puts "Check route status, DRC, unconstrained paths and interface assumptions before sign-off."
