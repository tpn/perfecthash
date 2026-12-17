// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

module router (
    input logic clk, reset, valid_in,
    input logic [63:0] key_in,
    output logic valid_out, hit,
    output logic [31:0] index_out
);
    `include "snapshot.svh"
    (* ram_style = "block" *) logic [W-1:0] left [0:(1<<A)-1];
    (* ram_style = "block" *) logic [W-1:0] right [0:(1<<A)-1];
    (* ram_style = "block" *) logic [63:0] tags [0:(1<<W)-1];
    initial begin
        $readmemh("left.hex", left);
        $readmemh("right.hex", right);
        $readmemh("tags.hex", tags);
    end

    logic [4:0] valid;
    logic [63:0] keys [0:4];
    logic [31:0] projected, product1, product2;
    logic [W-1:0] lhs, rhs, candidate, slot;
    logic [63:0] tag;

    // Input at edge t, output after edge t+5. No backpressure.
    always_ff @(posedge clk) begin
        projected <= selected;
        product1 <= projected * M1;
        product2 <= projected * M2;
        lhs <= left[product1[S1 +: A]];
        rhs <= right[product2[S2 +: A]];
        candidate <= lhs + rhs;
        tag <= tags[candidate];
        slot <= candidate;
        index_out <= 32'(slot);

        keys[0] <= key_in;
        for (integer i = 1; i < 5; i++) keys[i] <= keys[i-1];
        if (reset) begin
            valid <= '0;
            valid_out <= 0;
            hit <= 0;
        end else begin
            valid <= {valid[3:0], valid_in};
            valid_out <= valid[4];
            hit <= valid[4] && 32'(slot) < N && tag == keys[4];
        end
    end
endmodule
