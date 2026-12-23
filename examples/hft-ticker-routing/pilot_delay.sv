// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Metadata aligned with arithmetic and memory stages. Validity travels
// separately so these delays need no reset or clock enable.
module pilot_delay #(
    parameter integer WIDTH = 32,
    parameter integer STAGES = 1
) (
    input logic clk,
    input logic [WIDTH-1:0] d,
    output logic [WIDTH-1:0] q
);
    logic [WIDTH-1:0] pipe [0:STAGES-1];
    always_ff @(posedge clk) pipe[0] <= d;
    for (genvar i = 1; i < STAGES; i++) begin : delay
        always_ff @(posedge clk) pipe[i] <= pipe[i-1];
    end
    assign q = pipe[STAGES-1];
endmodule
