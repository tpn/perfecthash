# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Slightly tighter than the 3.103030... ns period of a 322.265625 MHz MAC.
create_clock -name mac_clk -period 3.103 [get_ports clk]
# Single-clock OOC interface budget, including synchronous reset.
set_input_delay  -clock mac_clk -max 0.500 [get_ports -filter {DIRECTION == IN && NAME != clk}]
set_input_delay  -clock mac_clk -min 0.000 [get_ports -filter {DIRECTION == IN && NAME != clk}]
set_output_delay -clock mac_clk -max 0.500 [all_outputs]
set_output_delay -clock mac_clk -min 0.000 [all_outputs]
