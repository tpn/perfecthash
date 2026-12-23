// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Each group holds up to four RAMB36s. Register each group's read data
// and four levels of 4:1 selection. The loader and lookup never overlap.
module pilot_memory #(
    parameter integer WIDTH = 8,
    parameter integer WORDS = 412095,
    parameter integer LOCAL_BITS = 14
) (
    input logic clk, wr,
    input logic [LOCAL_BITS+7:0] wr_addr,
    input logic [WIDTH-1:0] data,
    input logic [LOCAL_BITS+7:0] addr,
    output logic [WIDTH-1:0] q
);
    localparam integer SIZE = 1 << LOCAL_BITS;
    localparam integer GROUPS = (WORDS + SIZE - 1) / SIZE;
    wire [WIDTH-1:0] leaves [0:255];
    logic [WIDTH-1:0] level1 [0:63], level2 [0:15], level3 [0:3];
    logic [7:0] bank, bank_q;
    logic [5:0] sel1;
    logic [3:0] sel2;
    logic [1:0] sel3;

    for (genvar g = 0; g < 256; g++) begin : groups
        if (g < GROUPS) begin : active
            (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:SIZE-1];
            logic [WIDTH-1:0] ram_data, ram_data_q;
            always_ff @(posedge clk) begin
                if (wr && wr_addr[LOCAL_BITS +: 8] == 8'(g))
                    mem[wr_addr[LOCAL_BITS-1:0]] <= data;
                ram_data <= mem[addr[LOCAL_BITS-1:0]];
                ram_data_q <= ram_data;
            end
            assign leaves[g] = ram_data_q;
        end else begin : pad
            assign leaves[g] = '0;
        end
    end

    always_ff @(posedge clk) begin
        bank <= addr[LOCAL_BITS +: 8];
        bank_q <= bank;
        sel1 <= bank_q[7:2];
        sel2 <= sel1[5:2];
        sel3 <= sel2[3:2];
        for (integer i = 0; i < 64; i++)
            level1[i] <= leaves[4*i + 32'(bank_q[1:0])];
        for (integer i = 0; i < 16; i++)
            level2[i] <= level1[4*i + 32'(sel1[1:0])];
        for (integer i = 0; i < 4; i++)
            level3[i] <= level2[4*i + 32'(sel2[1:0])];
        q <= level3[sel3];
    end
endmodule
