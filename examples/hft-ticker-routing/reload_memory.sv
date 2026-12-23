// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// A host access and a lookup never overlap. Port A supports readback
// and writes. Port B supports lookups and frozen maintenance writes.
// Share the response tree. Synchronous read + output register + three
// four-way selections give the same five stages for every capacity.
module reload_memory #(
    parameter integer WIDTH = 32,
    parameter integer CAPACITY = 16384,
    parameter bit DISTRIBUTED = 0
) (
    input logic clk,
    input logic write_a, write_b, read_en,
    input logic [15:0] host_addr, lookup_addr,
    input logic [WIDTH-1:0] data,
    output logic [WIDTH-1:0] rdata_q
);
    localparam integer TILES = (CAPACITY + 1023) / 1024;
    wire [15:0] b_addr = (write_b || (DISTRIBUTED && read_en)) ?
                         host_addr : lookup_addr;
    wire [5:0] tile = read_en ? host_addr[15:10] : lookup_addr[15:10];
    logic [5:0] select_q, select_qq;
    logic [3:0] select_3;
    logic [1:0] select_4;
    wire [WIDTH-1:0] leaf [0:63];
    logic [WIDTH-1:0] group4 [0:15];
    logic [WIDTH-1:0] group16 [0:3];

    for (genvar i = 0; i < 64; i++) begin : tiles
        if (i >= TILES) begin : padding
            assign leaf[i] = '0;
        end else if (DISTRIBUTED) begin : lutram
            (* ram_style = "distributed" *) logic [WIDTH-1:0] mem [0:1023];
            logic [WIDTH-1:0] word, word_q;
            always_ff @(posedge clk) begin
                if (write_a && host_addr[15:10] == i)
                    mem[host_addr[9:0]] <= data;
                if (b_addr[15:10] == i) word <= mem[b_addr[9:0]];
                word_q <= word;
            end
            assign leaf[i] = word_q;
        end else begin : bram
            (* ram_style = "block" *) logic [WIDTH-1:0] mem [0:1023];
            logic [WIDTH-1:0] a, b, a_q, b_q;
            logic host_read, host_read_q;
            always @(posedge clk) begin
                if (host_addr[15:10] == i) begin
                    if (write_a) mem[host_addr[9:0]] <= data;
                    if (read_en) a <= mem[host_addr[9:0]];
                end
                a_q <= a;
                host_read <= read_en;
                host_read_q <= host_read;
            end
            always @(posedge clk) begin
                if (b_addr[15:10] == i) begin
                    if (write_b) mem[b_addr[9:0]] <= data;
                    if (!write_b && !write_a && !read_en) b <= mem[b_addr[9:0]];
                end
                b_q <= b;
            end
            assign leaf[i] = host_read_q ? a_q : b_q;
        end
    end

    always_ff @(posedge clk) begin
        select_q <= tile;
        select_qq <= select_q;
        select_3 <= select_qq[5:2];
        select_4 <= select_3[3:2];
        for (integer i = 0; i < 16; i++)
            group4[i] <= leaf[4*i + 32'(select_qq[1:0])];
        for (integer i = 0; i < 4; i++)
            group16[i] <= group4[4*i + 32'(select_3[1:0])];
        rdata_q <= group16[select_4];
    end
endmodule
