// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Eleven stages. Keep all 128 bits for the CompactPilot fold. Each
// addition advances by one 32-bit limb, including its carry.
module pilot_mul64 (
    input logic clk,
    input logic [63:0] a, b,
    output logic [127:0] product
);
    logic [63:0] ll, lh, hl, hh;
    pilot_mul m0(clk, a[31:0],  b[31:0],  ll);
    pilot_mul m1(clk, a[31:0],  b[63:32], lh);
    pilot_mul m2(clk, a[63:32], b[31:0],  hl);
    pilot_mul m3(clk, a[63:32], b[63:32], hh);

    logic [127:0] diag0, diag1;
    logic [32:0] low, high, limb1, limb2, shifted;
    logic [31:0] x, y, offset, word0, word3;
    logic [63:0] outer, words01;
    logic last;

    always_ff @(posedge clk) begin
        diag0 <= {hh, ll};
        low <= {1'b0, lh[31:0]} + {1'b0, hl[31:0]};
        x <= lh[63:32];
        y <= hl[63:32];

        diag1 <= diag0;
        offset <= low[31:0];
        high <= {1'b0, x} + {1'b0, y} + 33'(low[32]);

        word0 <= diag1[31:0];
        limb1 <= {1'b0, diag1[63:32]} + {1'b0, offset};
        shifted <= high;
        outer <= diag1[127:64];

        words01 <= {limb1[31:0], word0};
        limb2 <= {1'b0, outer[31:0]} + {1'b0, shifted[31:0]} + 33'(limb1[32]);
        word3 <= outer[63:32];
        last <= shifted[32];

        product <= {word3 + 32'(last) + 32'(limb2[32]), limb2[31:0], words01};
    end
endmodule
